"""Extract the target features shared by online training and cache generation."""

from dataclasses import dataclass
from functools import partial

import torch


@dataclass(frozen=True)
class TargetForwardResult:
    target_hidden_states: torch.Tensor
    target_last_hidden_states: torch.Tensor


def _bounded_delta_rule(
    query, key, value, *, g, beta, initial_state=None, output_final_state=False,
    kernel, segment_length, **kwargs,
):
    # The eager HF kernel expands its work buffers to FP32 over the sequence.
    # Segment at multiples of its native 64-token blocks and carry the FP32 state.
    length = query.shape[1]
    if length <= segment_length:
        return kernel(query, key, value, g=g, beta=beta, initial_state=initial_state,
                      output_final_state=output_final_state, **kwargs)
    output = torch.empty_like(value)
    state = initial_state
    for start in range(0, length, segment_length):
        end = min(start + segment_length, length)
        sl = slice(start, end)
        segment, state = kernel(
            query[:, sl], key[:, sl], value[:, sl], g=g[:, sl], beta=beta[:, sl],
            initial_state=state, output_final_state=end < length or output_final_state,
            **kwargs,
        )
        output[:, sl].copy_(segment)
    return output, state


def limit_qwen_target_working_memory(backbone):
    if backbone.config.model_type != "qwen3_5_text":
        return
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

    for layer in backbone.layers:
        attention = getattr(layer, "linear_attn", None)
        if getattr(attention, "chunk_gated_delta_rule", None) is torch_chunk_gated_delta_rule:
            attention.chunk_gated_delta_rule = partial(
                _bounded_delta_rule, kernel=torch_chunk_gated_delta_rule, segment_length=8192,
            )


def _get_target_backbone(target_model):
    model_type = str(target_model.config.model_type)
    if model_type in ("gemma4", "gemma4_unified"):
        if hasattr(target_model, "language_model"):
            return target_model.language_model
        if hasattr(target_model, "model") and hasattr(target_model.model, "language_model"):
            return target_model.model.language_model
        assert False, "Gemma4 target model must expose a text language_model."
    return getattr(target_model, "model", target_model)


def _get_hook_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Unsupported target hook output type: {type(output)!r}")


def run_target_forward_with_hooks(
    *,
    target_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_layer_ids,
):
    backbone = _get_target_backbone(target_model)
    layer_modules = backbone.layers
    target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
    captured_hidden_states = {}
    handles = []

    def capture_layer(layer_id: int):
        def hook(_module, _inputs, output):
            captured_hidden_states[layer_id] = _get_hook_tensor(output).detach()

        return hook

    try:
        if -1 in target_layer_ids:
            handles.append(
                backbone.embed_tokens.register_forward_hook(capture_layer(-1))
            )
        for layer_id in target_layer_ids:
            if layer_id < 0:
                continue
            handles.append(
                layer_modules[layer_id].register_forward_hook(capture_layer(layer_id))
            )

        with torch.no_grad():
            target_output = target_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                use_cache=False,
            )
            target_last_hidden_states = target_output.last_hidden_state.detach()
            target_hidden_states = torch.cat(
                [captured_hidden_states[layer_id] for layer_id in target_layer_ids],
                dim=-1,
            )
    finally:
        for handle in handles:
            handle.remove()
        captured_hidden_states.clear()

    return TargetForwardResult(
        target_hidden_states=target_hidden_states,
        target_last_hidden_states=target_last_hidden_states,
    )
