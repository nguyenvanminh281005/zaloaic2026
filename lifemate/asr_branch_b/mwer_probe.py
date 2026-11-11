"""How much MWER signal a checkpoint has on train clips, before paying for a full epoch.

MWER gradient for an utterance is p_i * (errors_i - expected_errors): it is zero when all
N-best hypotheses have the same word-error count. This decodes N-best for a random sample
of train clips and reports the share of clips where error counts differ (= clips that
give an MWER gradient), with the same generation and scoring as train_mwer.py.
"""
import argparse
import json
import random
from pathlib import Path

from src.asr import read_wav
from train import load_clips, load_training_components
from train_mwer import (add_augment_args, clip_features, generate_candidates, risk_coefficients,
                        sequence_score, unique_hypotheses, word_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--nbest", type=int, default=4)
    parser.add_argument("--clips", type=int, default=300)
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--precision", choices=("fp16", "bf16"), default="bf16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    add_augment_args(parser)
    args = parser.parse_args()
    torch, processor, tokenizer, model = load_training_components(args.checkpoint, {"language": "vi"})
    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16
    model.eval()
    clips = load_clips(args.data_dir, "train")
    clips = random.Random(args.seed).sample(clips, min(args.clips, len(clips)))
    start, eos = model.config.decoder_start_token_id, tokenizer.eos_token_id
    rows = []
    prefix_length = len(tokenizer.prefix_tokens) - 1
    for number, clip in enumerate(clips):
        rng = random.Random(f"{args.seed}-probe-{number}")
        features = clip_features(processor, read_wav(clip.audio), args, rng).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
            generated = generate_candidates(model, features, tokenizer.prefix_tokens, args.nbest, args.max_new_tokens)
            hypotheses = unique_hypotheses(generated, start, eos)
            scores = [sequence_score(model, features, h, prefix_length)[0] for h in hypotheses]
        errors = [word_errors(clip.text, tokenizer.decode(h, skip_special_tokens=True)) for h in hypotheses]
        expected = float(risk_coefficients(torch.stack(scores), torch.tensor(errors, dtype=torch.float32, device="cuda"))[1]) if scores else 0.0
        rows.append({"audio": clip.relative_audio, "complete": len(hypotheses), "errors": errors, "expected_errors": expected})
    n = len(rows)
    useful = sum(1 for r in rows if len(set(r["errors"])) > 1)
    top_wrong = sum(1 for r in rows if r["errors"] and r["errors"][0] > 0)
    oracle_better = sum(1 for r in rows if r["errors"] and min(r["errors"]) < r["errors"][0])
    summary = {
        "checkpoint": str(args.checkpoint), "clips": n, "nbest": args.nbest,
        "clips_with_mwer_gradient": useful, "share_with_mwer_gradient": round(useful / n, 4),
        "top_beam_has_errors": top_wrong, "a_lower_beam_is_better": oracle_better,
        "fewer_than_2_complete": sum(1 for r in rows if r["complete"] < 2),
        "mean_top_beam_errors": round(sum(r["errors"][0] for r in rows if r["errors"]) / n, 4),
        "mean_expected_errors": round(sum(r["expected_errors"] for r in rows) / n, 4),
        "augment": bool(args.augment),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"summary": summary, "rows": rows}, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
