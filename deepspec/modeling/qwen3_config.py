from copy import deepcopy

from transformers import Qwen3Config


def full_attention_draft_config(target_config, num_layers):
    """Use the target text dimensions with Qwen3 full-head, one-dimensional RoPE."""
    text = target_config.get_text_config()
    if text.model_type == "qwen3_5_text":
        fields = (
            "vocab_size", "hidden_size", "intermediate_size", "num_attention_heads",
            "num_key_value_heads", "head_dim", "hidden_act", "rms_norm_eps",
            "attention_bias", "attention_dropout", "max_position_embeddings",
            "pad_token_id", "bos_token_id", "eos_token_id",
        )
        config = Qwen3Config(
            **{name: getattr(text, name) for name in fields},
            num_hidden_layers=num_layers,
            rope_parameters={"rope_type": "default", "rope_theta": text.rope_parameters["rope_theta"]},
        )
    else:
        config = deepcopy(text)
    config.num_hidden_layers = num_layers
    config.layer_types = ["full_attention"] * num_layers
    config.tie_word_embeddings = False
    return config
