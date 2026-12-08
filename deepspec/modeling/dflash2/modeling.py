import torch

from deepspec.modeling.dmtp.qwen3.modeling import QwenDMTP7Layer
from .selector import CandidateSelector, Qwen3SelectorModel


class Qwen3DFlash2Model(Qwen3SelectorModel):
    first_prediction_slot = 1
    anchor_padding_multiple = 64
    # The convolution-wrapped pre-norm layer is shared with DMTP7.
    decoder_layer_cls = QwenDMTP7Layer
    _no_split_modules = ["QwenDMTP7Layer"]

    def __init__(self, config):
        super().__init__(config)
        self.selector = CandidateSelector(config)
        self.post_init()

    def _align_target_hidden(self, target_last_hidden_states, target_pred_indices):
        # Bound cached low-precision logits to at most 4096 prediction rows per
        # microbatch. Long batches and other devices use checkpointed chunks.
        if (
            self.config.draft_tv_weight > 0
            and target_last_hidden_states.is_cuda
            and target_last_hidden_states.dtype in (torch.float16, torch.bfloat16)
            and not self.lm_head.weight.requires_grad
            and 0 < target_pred_indices.numel() <= 4096
            and not torch.compiler.is_compiling()
        ):
            from deepspec.modeling.mtp.fused_loss import BlockTeacherProjection

            return BlockTeacherProjection(self.lm_head, target_last_hidden_states, target_pred_indices)
        return super()._align_target_hidden(target_last_hidden_states, target_pred_indices)
