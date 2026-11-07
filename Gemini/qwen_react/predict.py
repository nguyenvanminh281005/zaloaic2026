"""Predict an unlabeled test split using a local Qwen LoRA adapter and real tools."""
import argparse
import copy
import json
import hashlib
import math
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from .config import load, write_json


DEFAULT_PLANS = [
    {'temperature': 0.2, 'top_p': 0.8, 'top_k': 20},
    {'temperature': 0.6, 'top_p': 0.9, 'top_k': 40},
    {'temperature': 0.9, 'top_p': 0.95, 'top_k': 80},
]


def progress_snapshot(started, completed, total, now=None):
    elapsed = max(0.0, (time.monotonic() if now is None else now) - started)
    remaining = max(0, total - completed)
    eta = elapsed * remaining / completed if completed else None
    return {'completed_units': completed, 'total_units': total, 'elapsed_seconds': elapsed,
            'eta_seconds': eta, 'percent': 100 * completed / total if total else 100.0}


def duration(seconds):
    if seconds is None:
        return '--:--:--'
    value = max(0, round(seconds))
    return f'{value // 3600:02d}:{value % 3600 // 60:02d}:{value % 60:02d}'


def update_prediction_counts(counts, result):
    """Disjoint 2-vote/3-vote buckets; count final submission abstentions."""
    if result['prediction']['type'] == 'abstain':
        counts['abstain'] += 1
    if result.get('status') == 'completed' and result['prediction']['type'] != 'abstain':
        votes = result.get('selection', {}).get('votes', 0)
        if votes == 2:
            counts['agreement_2'] += 1
        elif votes == 3:
            counts['agreement_3'] += 1


def validate_plans(plans):
    if not isinstance(plans, list) or len(plans) != 3:
        raise ValueError('Sampling config must contain exactly three profiles')
    for profile in plans:
        if not isinstance(profile, dict) or set(profile) != {'temperature', 'top_p', 'top_k'}:
            raise ValueError('Each profile requires temperature, top_p and top_k')
        for key in ('temperature', 'top_p'):
            value = profile[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if profile['top_p'] > 1:
            raise ValueError('top_p must be <= 1')
        if type(profile['top_k']) is not int or profile['top_k'] < 1:
            raise ValueError('top_k must be a positive integer')
    if len({json.dumps(p, sort_keys=True) for p in plans}) != 3:
        raise ValueError('Use three different sampling profiles')
    return plans


def select_prediction(question_id, candidates):
    """Require agreement from >=2 independent, completed rollouts; ties abstain."""
    votes = {}
    for candidate in candidates:
        prediction = candidate.get('prediction', {})
        if candidate['status'] != 'completed' or prediction.get('type') == 'abstain':
            continue
        key = json.dumps(prediction, sort_keys=True, ensure_ascii=False, allow_nan=False)
        votes.setdefault(key, []).append(candidate['plan_id'])
    winner = max(votes, key=lambda key: len(votes[key]), default=None)
    if winner is not None and len(votes[winner]) >= 2:
        return {'status': 'completed', 'prediction': json.loads(winner),
                'selection': {'method': 'exact_json_majority', 'agreeing_plans': votes[winner], 'votes': len(votes[winner])}}
    return {'status': 'error' if all(c['status'] == 'error' for c in candidates) else 'no_consensus',
            'prediction': {'id': question_id, 'type': 'abstain'},
            'selection': {'method': 'exact_json_majority', 'agreeing_plans': [],
                          'votes': 0, 'reason': 'Fewer than two completed plans agree on a non-abstain answer'}}


def run_plans(question, template, rulebook, plans, seed, backend_factory, generate_factory,
              tokenizer, max_length, max_new_tokens, rollout_fn, retrieved_examples=None,
              on_plan_finished=None):
    from src.logging_utils import to_submission_record
    candidates = []
    question_seed = int.from_bytes(hashlib.sha256(question['id'].encode()).digest()[:4], 'big')
    for index, sampling in enumerate(plans):
        backend = None
        plan_seed = (seed + question_seed + index) % (2**32)
        candidate = {'plan_id': index + 1, 'sampling': sampling, 'seed': plan_seed}
        plan_started = time.monotonic()
        try:
            backend = backend_factory()
            record = build_record(question, template, backend.db, rulebook, retrieved_examples)
            candidate.update(rollout_fn(record, tokenizer, generate_factory(sampling, plan_seed),
                                        backend, max_length, max_new_tokens))
            candidate['workspace'] = str(backend.directory)
            prediction = {'id': question['id'], 'type': 'abstain'}
            if candidate['status'] == 'completed':
                answer = json.loads(candidate['answer'])
                if not isinstance(answer, dict):
                    raise ValueError('Final answer must be a JSON object')
                prediction = to_submission_record({**answer, 'id': question['id']})
                # Also reject nonfinite values before voting/logging.
                json.dumps(prediction, allow_nan=False)
                if prediction['type'] == 'abstain' and answer.get('type') != 'abstain':
                    raise ValueError('Invalid final submission answer')
            candidate['prediction'] = prediction
        except Exception as exc:
            candidate.update(status='error', error=f'{type(exc).__name__}: {exc}',
                             prediction={'id': question['id'], 'type': 'abstain'})
        finally:
            if backend is not None:
                backend.close()
        candidates.append(candidate)
        candidate['elapsed_seconds'] = time.monotonic() - plan_started
        if on_plan_finished:
            on_plan_finished(index + 1, candidate['status'])
    return {**select_prediction(question['id'], candidates), 'plans': candidates}


def build_record(question, template, db, rulebook, retrieved_examples=None):
    """Reuse only system/tool definitions; never copy training answers or users."""
    context = {'business_id': question['business_id'], 'readme': db.readme_text,
               'tables': {name: asdict(meta) for name, meta in db.tables.items()},
               'rulebook': rulebook}
    payload = {k: question[k] for k in ('id', 'question', 'as_of_date')}
    payload['business_context'] = context
    if retrieved_examples:
        payload['retrieved_examples'] = copy.deepcopy(retrieved_examples)
        payload['retrieval_guidance'] = (
            'Các ví dụ được chọn bằng BM25 chỉ trên câu hỏi. Đây là tài liệu tham khảo, '
            'không phải dữ liệu hay kết quả của câu hỏi hiện tại. Áp dụng schema, quy tắc và '
            'as_of_date hiện tại; không sao chép nguyên tên bảng/cột hoặc ngày của ví dụ. '
            'View rag_* trong ví dụ là tên minh họa: dùng tên step_* mà tool thực tế trả về. '
            'Chỉ trả lời dựa trên kết quả tool đã chạy cho câu hỏi hiện tại.')
    system = next(m for m in template['messages'] if m['role'] == 'system')
    return {'id': question['id'], 'tools': copy.deepcopy(template['tools']), 'messages': [
        copy.deepcopy(system),
        {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)},
        # normalize() expects an assistant-ending conversation; rollout discards
        # everything after the last user, so this empty sentinel is never input.
        {'role': 'assistant', 'content': ''}]}


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--adapter', help='Saved adapter/ or a PEFT checkpoint directory')
    parser.add_argument('--model-repo', help='Hugging Face adapter repo, owner/name')
    parser.add_argument('--model-revision', default='main', help='Hugging Face model branch/tag/commit')
    parser.add_argument('--data-root', default='public_test')
    parser.add_argument('--output', default='results/qwen35/public-test')
    parser.add_argument('--template', help='Native SFT JSONL; only system/tools are reused')
    parser.add_argument('--limit', type=int, default=0, help='0 runs all questions')
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--max-context-length', type=int, help='Inference context override')
    parser.add_argument('--prepare-only', action='store_true', help='Build test prompts without loading a model')
    parser.add_argument('--sampling-config', help='JSON file containing exactly 3 temperature/top_p/top_k profiles')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument('--rag-corpus', default='results/rag_train_steps_v1/chunks.jsonl')
    parser.add_argument('--no-rag', action='store_true', help='Disable question-only BM25 retrieval')
    args = parser.parse_args()
    if args.limit < 0 or args.max_new_tokens < 1:
        parser.error('limit must be >= 0; max-new-tokens must be positive')
    if args.adapter and args.model_repo:
        parser.error('Choose --adapter or --model-repo, not both')
    if not args.prepare_only and not (args.adapter or args.model_repo):
        parser.error('--adapter or --model-repo is required for prediction')
    config = load(args.config)
    from .retrieval import QuestionBM25
    retriever = None if args.no_rag else QuestionBM25.from_path(args.rag_corpus)
    rag_config = {'enabled': retriever is not None, 'top_k': 3, 'ranking_field': 'question',
                  'method': 'BM25', 'k1': 1.5, 'b': 0.75,
                  'source_sha256': getattr(retriever, 'source_sha256', None)}
    plans = validate_plans(json.loads(Path(args.sampling_config).read_text(encoding='utf-8'))
                           if args.sampling_config else copy.deepcopy(DEFAULT_PLANS))
    if args.max_context_length is not None:
        if args.max_context_length <= args.max_new_tokens:
            parser.error('max-context-length must exceed max-new-tokens')
        config['max_seq_length'] = args.max_context_length
    root = Path(args.data_root)
    questions = [json.loads(s) for s in (root/'questions.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    if len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Duplicate test question IDs')
    if args.limit:
        questions = questions[:args.limit]
    with Path(args.template or config['data']).open(encoding='utf-8') as stream:
        template = next(json.loads(line) for line in stream if line.strip())
    rulebook = (root/'rulebook.md').read_text(encoding='utf-8')
    destination = Path(args.output)
    if destination.exists():
        raise ValueError('Output already exists; choose a new --output to preserve previous predictions')
    if not args.prepare_only:
        if args.model_repo:
            from .model import download_adapter
            print(f'Downloading adapter {args.model_repo}@{args.model_revision}', flush=True)
            args.adapter = download_adapter(args.model_repo, args.model_revision)
        adapter = Path(args.adapter)
        if not (adapter/'adapter_config.json').is_file():
            raise ValueError('Adapter directory must contain adapter_config.json')
        training_manifest = adapter/'training_manifest.json'
        if training_manifest.exists():
            manifest = json.loads(training_manifest.read_text(encoding='utf-8'))
            if manifest['model_name'] != config['model_name']:
                raise ValueError('Adapter base model differs from config')
        from .model import load_model  # Unsloth must be imported before torch
        print(f'Loading model/adapter: {args.adapter} (ETA starts after model loading)', flush=True)
        model, tokenizer = load_model(config, adapter=args.adapter)
        import torch
        eos = {tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids('<|im_end|>')}
        eos.discard(None)

        def generate_factory(sampling, seed):
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

            def generate(inputs, limit):
                tensors = {k: torch.tensor([v], device=model.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    result = model.generate(**tensors, max_new_tokens=limit, do_sample=True,
                                            **sampling, eos_token_id=list(eos), pad_token_id=tokenizer.pad_token_id)
                generated = result[0, len(inputs['input_ids']):].tolist()
                text = tokenizer.decode(generated, skip_special_tokens=False)
                return text.replace('<|im_end|>', '').replace('<|endoftext|>', ''), bool(generated and generated[-1] in eos)
            return generate

    from src.ingest import ingest_business
    from src.logging_utils import append_submission_line
    from .backend import BusinessBackend
    from .agent import rollout
    destination.mkdir(parents=True)
    write_json(destination/'run.json', {'config': config, 'arguments': vars(args), 'questions': len(questions), 'sampling_plans': plans, 'rag': rag_config})
    counts = Counter()
    plan_counts = Counter()
    prediction_counts = {'abstain': 0, 'agreement_2': 0, 'agreement_3': 0}
    started = time.monotonic()
    units_per_question = 1 if args.prepare_only else len(plans)
    total_units = len(questions) * units_per_question
    write_json(destination/'progress.json', {**progress_snapshot(started, 0, total_units),
               'completed_questions': 0, 'total_questions': len(questions), 'stage': 'starting',
               'prediction_counts': prediction_counts})
    print(f'Starting {len(questions)} questions; {units_per_question} rollout(s)/question; ETA --:--:--', flush=True)
    filename = 'prompts.jsonl' if args.prepare_only else 'trajectories.jsonl'
    submission = None if args.prepare_only else (destination/'submission.jsonl').open('w', encoding='utf-8')
    try:
        with (destination/filename).open('w', encoding='utf-8') as logs:
            for index, question in enumerate(questions, 1):
                backend = None
                retrieved = []
                question_started = time.monotonic()

                def on_plan_finished(plan_id, plan_status):
                    progress = progress_snapshot(started, (index - 1) * units_per_question + plan_id, total_units)
                    write_json(destination/'progress.json', {**progress, 'stage': 'plan_completed',
                               'question_id': question['id'], 'plan_id': plan_id, 'plan_status': plan_status,
                               'completed_questions': index - 1, 'total_questions': len(questions),
                               'prediction_counts': prediction_counts})
                    print(f'[{index}/{len(questions)} plan {plan_id}/{len(plans)}] {plan_status}'
                          f' | elapsed {duration(progress["elapsed_seconds"])} | ETA {duration(progress["eta_seconds"])}', flush=True)
                try:
                    retrieved = retriever.search(question['question'], question['id'], top_k=3) if retriever else []
                    # Each sampled rollout owns its own live database/workspace.
                    if args.prepare_only:
                        db = ingest_business(root/'data'/question['business_id'])
                        try:
                            result = build_record(question, template, db, rulebook, retrieved)
                        finally:
                            db.close()
                        result['messages'] = result['messages'][:-1]
                        status = 'prepared'
                    else:
                        stub = {'messages': [{'role': 'user', 'content': json.dumps({
                            **{k: question[k] for k in ('id', 'question', 'as_of_date')},
                            'business_context': {'business_id': question['business_id']}})}]}
                        result = run_plans(question, template, rulebook, plans, args.seed,
                                           lambda: BusinessBackend(stub, root, destination/'workspaces'),
                                           generate_factory, tokenizer, config['max_seq_length'],
                                           args.max_new_tokens, rollout, retrieved, on_plan_finished)
                        status = result['status']
                        plan_counts.update(p['status'] for p in result['plans'])
                except Exception as exc:
                    status = 'error'
                    result = {'error': f'{type(exc).__name__}: {exc}',
                              'prediction': {'id': question['id'], 'type': 'abstain'}}
                finally:
                    if backend is not None:
                        backend.close()
                counts[status] += 1
                result['elapsed_seconds'] = time.monotonic() - question_started
                result['retrieval'] = {'method': 'BM25', 'ranking_field': 'question',
                                       'hits': [{'id': d['id'], 'question': d['question'], 'score': d['score']} for d in retrieved]}
                if submission is not None:
                    append_submission_line(submission, result['prediction'])
                    update_prediction_counts(prediction_counts, {**result, 'status': status})
                result['running_prediction_counts'] = dict(prediction_counts)
                logs.write(json.dumps({'id': question['id'], **result, 'status': status}, ensure_ascii=False)+'\n')
                logs.flush()
                progress = progress_snapshot(started, index * units_per_question, total_units)
                write_json(destination/'progress.json', {**progress, 'stage': 'question_completed',
                           'completed_questions': index, 'total_questions': len(questions),
                           'question_id': question['id'], 'status': status,
                           'prediction_counts': prediction_counts})
                print(f'[{index}/{len(questions)}] {question["id"]}: {status}'
                      f' | question {duration(result["elapsed_seconds"])}'
                      f' | elapsed {duration(progress["elapsed_seconds"])} | ETA {duration(progress["eta_seconds"])}'
                      f' | abstain={prediction_counts["abstain"]}'
                      f' | agree2={prediction_counts["agreement_2"]}'
                      f' | agree3={prediction_counts["agreement_3"]}', flush=True)
    finally:
        if submission is not None:
            submission.close()
    write_json(destination/'summary.json', {'examples': len(questions), 'statuses': dict(counts),
               'plan_statuses': dict(plan_counts), 'plans_per_question': len(plans),
               'elapsed_seconds': time.monotonic() - started,
               'prediction_counts': prediction_counts,
               'note': 'Three sampled rollouts; exact JSON majority >=2, otherwise abstain. Unlabeled: no accuracy.'})
    if counts['error']:
        raise SystemExit('Some questions failed; inspect logs and summary.json')


if __name__ == '__main__':
    main()
