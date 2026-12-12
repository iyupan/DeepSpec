from deepspec.modeling.dmtpshare.config import build_draft_config
from deepspec.modeling.dmtpshare.modeling import QwenDMTPShareModel
from deepspec.trainer.dflash2_trainer import draft_selector_environment_options
from deepspec.trainer.dmtp_residual_trainer import QwenDMTPResidualTrainer


class QwenDMTPShareTrainer(QwenDMTPResidualTrainer):
    environment_options = draft_selector_environment_options("DMTPSHARE")

    def _build_draft_model(self, *, target_config, model_args):
        config = build_draft_config(target_config, model_args, resume_dir=self.resume_checkpoint_dir)
        return QwenDMTPShareModel(config)
