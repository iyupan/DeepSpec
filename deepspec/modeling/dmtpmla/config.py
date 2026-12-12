from deepspec.modeling.dmtpswa.config import build_draft_config as build_swa_config, validate_resume


MLA_FIELDS = ("num_attention_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")


def build_draft_config(target_config, model_args, *, resume_dir=None):
    config = build_swa_config(target_config, model_args)
    config.architectures = ["QwenDMTPMLAModel"]
    for name in MLA_FIELDS:
        value = model_args.get(name, config.num_attention_heads if name == "num_attention_heads" else None)
        if type(value) is not int or value <= 0:
            raise ValueError(f"DMTPMLA requires a positive integer model.{name}")
        setattr(config, name, value)
    if config.qk_rope_head_dim % 2:
        raise ValueError("qk_rope_head_dim must be even")
    config.head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    config.num_key_value_heads = 1
    validate_resume(config, resume_dir, MLA_FIELDS)
    return config
