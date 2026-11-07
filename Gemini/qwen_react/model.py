"""Import Unsloth before torch/transformers (required for its patches)."""


def download_adapter(repo_id, revision='main'):
    """Download inference artifacts only; private repositories use local HF auth."""
    from huggingface_hub import snapshot_download
    return snapshot_download(repo_id=repo_id, repo_type='model', revision=revision,
                             allow_patterns=['adapter_config.json', 'adapter_model.safetensors',
                                             'adapter_model.bin', 'tokenizer*', '*tokens*.json',
                                             '*processor*.json', '*.jinja', 'vocab.json', 'merges.txt'])


def text_tokenizer(tokenizer_or_processor):
    """Unsloth may return a multimodal Processor for text-only Qwen3.5."""
    tokenizer = getattr(tokenizer_or_processor, 'tokenizer', None)
    if tokenizer is None:
        tokenizer = tokenizer_or_processor
    required = ('convert_tokens_to_ids', 'apply_chat_template', 'decode', 'save_pretrained')
    missing = [name for name in required if not callable(getattr(tokenizer, name, None))]
    if missing:
        raise TypeError(f'Expected a text tokenizer, got {type(tokenizer).__name__}; missing {missing}')
    if not getattr(tokenizer, 'chat_template', None):
        template = getattr(tokenizer_or_processor, 'chat_template', None)
        if isinstance(template, str) and template:
            tokenizer.chat_template = template
        else:
            raise ValueError('Text tokenizer has no chat template')
    if getattr(tokenizer, 'eos_token_id', None) is None:
        raise ValueError('Text tokenizer has no EOS token ID')
    return tokenizer


def load_model(config, adapter=None, training=False, revision=None):
    from unsloth import FastLanguageModel
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=adapter or config["model_name"],
        max_seq_length=config["max_seq_length"],
        load_in_4bit=config["load_in_4bit"],
        load_in_16bit=not config["load_in_4bit"],
        full_finetuning=False,
        fast_inference=False,
        device_map={"": 0},
        **({"revision": revision} if revision and not adapter else {}),
    )
    tokenizer = text_tokenizer(tokenizer)
    if training:
        model = FastLanguageModel.get_peft_model(
            model, r=config["rank"], lora_alpha=config["lora_alpha"],
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0, bias="none", random_state=config["seed"],
            use_gradient_checkpointing="unsloth",
            max_seq_length=config["max_seq_length"],
        )
        model.config.use_cache = False
        if config["load_in_4bit"] and not any(
            "Linear4bit" in type(m).__name__ for m in model.modules()
        ):
            raise RuntimeError("Requested 4-bit but no Linear4bit layers found")
        unexpected = [name for name, p in model.named_parameters()
                      if p.requires_grad and "lora_" not in name]
        if unexpected:
            raise RuntimeError(f"Unexpected trainable base/vision weights: {unexpected[:10]}")
        model.print_trainable_parameters()
    else:
        FastLanguageModel.for_inference(model)
    return model, tokenizer
