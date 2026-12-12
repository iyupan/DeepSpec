from deepspec.modeling.dmtpmla.config import build_draft_config
from deepspec.modeling.dmtpmla.modeling import QwenDMTPMLAModel
from deepspec.trainer.dflash2_trainer import draft_selector_environment_options
from deepspec.trainer.dmtp_residual_trainer import QwenDMTPResidualTrainer


class QwenDMTPMLATrainer(QwenDMTPResidualTrainer):
    environment_options = draft_selector_environment_options("DMTPMLA")

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args, resume_dir=self.resume_checkpoint_dir)
        return QwenDMTPMLAModel(config)
