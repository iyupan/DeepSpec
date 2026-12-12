from deepspec.modeling.dmtpswa.config import build_draft_config
from deepspec.modeling.dmtpswa.modeling import QwenDMTPSWAModel
from deepspec.trainer.dflash2_trainer import draft_selector_environment_options
from deepspec.trainer.dmtp_residual_trainer import QwenDMTPResidualTrainer


class QwenDMTPSWATrainer(QwenDMTPResidualTrainer):
    environment_options = draft_selector_environment_options("DMTPSWA")

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args, resume_dir=self.resume_checkpoint_dir)
        return QwenDMTPSWAModel(config)
