import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from train import parse_args


ROOT = Path(__file__).resolve().parents[1]
RECIPE = "config/dflash2/dflash2_qwen3_8_27b_4k.py"
BASH = shutil.which("bash") or shutil.which("bash", path=r"C:\Program Files\Git\bin")


@unittest.skipUnless(BASH, "requires Bash")
class TestLaunchParallel(unittest.TestCase):
    def launch(self, script, env, *args):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / "scripts/train"
            scripts.mkdir(parents=True)
            for name in {"launch_parallel.sh", script}:
                shutil.copy2(ROOT / "scripts/train" / name, scripts / name)
            # Capture the exact argv passed across the real Bash exec boundary.
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            python.write_bytes(b"#!/usr/bin/env bash\nprintf '%s\\0' \"$@\"\n")
            python.chmod(0o755)
            clean_env = {k: v for k, v in os.environ.items() if k.upper() in
                         {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME"}}
            run = subprocess.run([BASH, "scripts/train/" + script, *args], cwd=root,
                                 env={**clean_env, **env}, check=True, capture_output=True)
        argv = run.stdout.decode().split("\0")[:-1]
        with patch.object(sys, "argv", argv), patch.dict(os.environ, {**clean_env, **env}, clear=True):
            return parse_args()

    def test_recipe_and_overrides_without_cli(self):
        env = {
            "CONFIG_PATH": RECIPE,
            "MODEL_PATH": "/models/a'b with spaces", "DFLASH2_TOP_K": "8",
            "DFLASH2_SELECTOR_MISS_POLICY": "strict", "DFLASH2_SELECTOR_TV_WEIGHT": "0.25",
            "DFLASH2_DRAFT_CE_WEIGHT": "0.75", "DFLASH2_DRAFT_TV_WEIGHT": "0.4",
            "DFLASH2_SELECTOR_CE_WEIGHT": "0.5", "DFLASH2_POSITION_WEIGHTING": "dpace",
            "DFLASH2_DPACE_ALPHA": "0.8", "DFLASH2_LOSS_DECAY_GAMMA": "2",
            "DEEPSPEC_OPT__MODEL__TARGET_LAYER_IDS": "[1, 3, 5]",
            "DEEPSPEC_OPT__TRAIN__TORCH_COMPILE": "true", "DEEPSPEC_OPT__SEED": "77",
            "DEEPSPEC_OPT__DATA__TRAIN_DATA_PATH": "'/data/path with spaces/x=y.jsonl'",
            "TRAIN_OPTS": "model.dpace_alpha=0.6\nlogging.logging_steps=2",
        }
        for script in ("launch_parallel.sh", "launch_dflash2_qwen3_8_27b_4k.sh"):
            with self.subTest(script=script):
                cfg = self.launch(script, env)
                self.assertEqual(cfg.model.top_k, 8)
                self.assertEqual(cfg.model.target_model_name_or_path, env["MODEL_PATH"])
                self.assertEqual(cfg.model.selector_miss_policy, "strict")
                self.assertEqual(cfg.model.selector_tv_weight, 0.25)
                self.assertEqual((cfg.model.draft_ce_weight, cfg.model.draft_tv_weight), (0.75, 0.4))
                self.assertEqual((cfg.model.selector_ce_weight, cfg.model.position_weighting), (0.5, "dpace"))
                self.assertEqual(cfg.model.loss_decay_gamma, 2)
                self.assertIn("model.dpace_alpha=0.8", cfg._origin_opts)
                self.assertEqual(cfg.model.target_layer_ids, [1, 3, 5])
                self.assertIs(cfg.train.torch_compile, True)
                self.assertEqual(cfg.data.train_data_path, "/data/path with spaces/x=y.jsonl")
                self.assertEqual((cfg.seed, cfg.model.dpace_alpha, cfg.logging.logging_steps), (77, 0.6, 2))

    def test_dmtp7_selector_switch_and_weights(self):
        env = {"DMTP7_USE_SELECTOR": "1", "DMTP7_SELECTOR_RANK": "64", "DMTP7_TOP_K": "8",
               "DMTP7_DRAFT_CE_WEIGHT": "0.05", "DMTP7_DRAFT_TV_WEIGHT": "0.9",
               "DMTP7_SELECTOR_CE_WEIGHT": "0.05", "DMTP7_SELECTOR_TV_WEIGHT": "0.9"}
        for recipe in ("dmtp7_qwen3_8_27b", "dmtp7_qwen3_8_27b_4k"):
            env["CONFIG_PATH"] = f"config/dmtp7/{recipe}.py"
            cfg = self.launch("launch_parallel.sh", env)
            self.assertTrue(cfg.model.use_selector)
            self.assertTrue(cfg.exp_name.endswith("_selector"))
            self.assertEqual((cfg.model.selector_rank, cfg.model.top_k), (64, 8))
            self.assertEqual((cfg.model.draft_ce_weight, cfg.model.draft_tv_weight,
                              cfg.model.selector_ce_weight, cfg.model.selector_tv_weight),
                             (0.05, 0.9, 0.05, 0.9))
            off = self.launch("launch_parallel.sh", env, "--opts", "model.use_selector=false")
            self.assertFalse(off.model.use_selector)
            self.assertFalse(off.exp_name.endswith("_selector"))

    def test_dmtp7_layout_switch(self):
        for suffix in ("", "_4k"):
            recipe = f"config/dmtp7/dmtp7_qwen3_8_27b{suffix}.py"
            original = self.launch("launch_parallel.sh", {"CONFIG_PATH": recipe})
            self.assertEqual(original.model.layout, "original")
            for layout in ("hidden", "predecessor"):
                cfg = self.launch("launch_parallel.sh", {"CONFIG_PATH": recipe, "DMTP7_LAYOUT": layout})
                self.assertEqual(cfg.model.layout, layout)
                self.assertEqual(cfg.exp_name, original.exp_name + "_" + layout)

    def test_dmtp_environment_options(self):
        recipe = "config/dmtp/dmtp_qwen3_8_27b_4k.py"
        options = dict(draft_ce_weight=0, draft_tv_weight=0.4, selector_ce_weight=0.5,
                       selector_tv_weight=0.25, position_weighting="dpace", dpace_alpha=0.8,
                       loss_decay_gamma=2, selector_miss_policy="strict", top_k=8)
        env = {f"DMTP_{key.upper()}": str(value) for key, value in options.items()}
        cfg = self.launch("launch_parallel.sh", {"CONFIG_PATH": recipe, **env})
        self.assertEqual({key: cfg.model[key] for key in options}, options)
        cfg = self.launch("launch_parallel.sh", {"CONFIG_PATH": recipe, "DFLASH2_DRAFT_TV_WEIGHT": "9"})
        self.assertEqual(cfg._origin_opts, [])
        cfg = self.launch("launch_parallel.sh", {"CONFIG_PATH": RECIPE, **env})
        self.assertEqual(cfg._origin_opts, [])
        for dmtp_recipe in (recipe, "config/dmtp/dmtp_qwen3_8_27b_incoai_4k.py"):
            base = self.launch("launch_parallel.sh", {"CONFIG_PATH": dmtp_recipe})
            on = self.launch("launch_parallel.sh", {"CONFIG_PATH": dmtp_recipe, "DMTP_SLOT_INPUT_NORM": "1"})
            self.assertTrue(on.model.slot_input_norm)
            self.assertEqual(on.exp_name, base.exp_name + "_slot_input_norm")
            off = self.launch("launch_parallel.sh", {"CONFIG_PATH": dmtp_recipe, "DMTP_SLOT_INPUT_NORM": "1"},
                              "--opts", "model.slot_input_norm=false")
            self.assertFalse(off.model.slot_input_norm)
            self.assertEqual(off.exp_name, base.exp_name)
        hidden = self.launch("launch_parallel.sh", {"CONFIG_PATH": recipe, "DMTP_LAYOUT": "hidden"})
        self.assertEqual((hidden.model.layout, hidden.model.block_size), ("hidden", 7))
        self.assertTrue(hidden.exp_name.endswith("_hidden"))
        both = self.launch("launch_parallel.sh",
                           {"CONFIG_PATH": recipe, "DMTP_LAYOUT": "hidden", "DMTP_SLOT_INPUT_NORM": "1"})
        self.assertEqual((both.model.layout, both.model.block_size, both.model.slot_input_norm), ("hidden", 7, True))
        self.assertTrue(both.exp_name.endswith("_slot_input_norm_hidden"))
        sandwich = self.launch(
            "launch_parallel.sh",
            {"CONFIG_PATH": recipe, "DMTP_SANDWICH_NORM": "1", "DMTP_SLOT_INPUT_NORM": "1", "DMTP_LAYOUT": "hidden"},
        )
        self.assertTrue(sandwich.model.sandwich_norm)
        self.assertTrue(sandwich.exp_name.endswith("_sandwich_slot_input_norm_hidden"))
        sandwich_off = self.launch(
            "launch_parallel.sh",
            {"CONFIG_PATH": recipe, "DMTP_SANDWICH_NORM": "1"},
            "--opts", "model.sandwich_norm=false",
        )
        self.assertFalse(sandwich_off.model.sandwich_norm)
        dflash = self.launch("launch_parallel.sh", {"CONFIG_PATH": RECIPE, "DMTP_LAYOUT": "hidden"})
        self.assertEqual(dflash._origin_opts, [])

        for recipe_path, expected_block in (
            ("config/dmtpswa/dmtpswa_qwen3_8_27b_4k.py", 7),
            ("config/dmtpcontext/dmtpcontext_qwen3_8_27b_4k.py", 6),
        ):
            base_cfg = self.launch("launch_parallel.sh", {"CONFIG_PATH": recipe_path})
            self.assertEqual((base_cfg.model.block_size, base_cfg.model.context_window), (expected_block, 2048))
            swa_128 = self.launch(
                "launch_parallel.sh",
                {
                    "CONFIG_PATH": recipe_path,
                    "DEEPSPEC_OPT__MODEL__CONTEXT_WINDOW": "128",
                    "DMTP_LAYOUT": "original",
                },
            )
            self.assertEqual(swa_128.model.context_window, 128)
            self.assertTrue(swa_128.exp_name.endswith("_swa128"))
            self.assertEqual(swa_128._origin_opts, ["model.context_window=128"])
        ctx_alias = self.launch(
            "launch_parallel.sh",
            {
                "CONFIG_PATH": "config/dmtpcontext/dmtpcontext_qwen3_8_27b_4k.py",
                "DMTPCONTEXT_CONTEXT_SOURCE": "mtp_fused",
                "DMTPCONTEXT_TOP_K": "8",
                "DMTPSWA_TOP_K": "4",
            },
        )
        self.assertEqual((ctx_alias.model.context_source, ctx_alias.model.top_k), ("mtp_fused", 8))
        self.assertTrue(ctx_alias.exp_name.endswith("_mtp_fused"))
        self.assertEqual(set(ctx_alias._origin_opts), {"model.context_source=mtp_fused", "model.top_k=8"})
        swa_ignores_ctx = self.launch(
            "launch_parallel.sh",
            {
                "CONFIG_PATH": "config/dmtpswa/dmtpswa_qwen3_8_27b_4k.py",
                "DMTPCONTEXT_CONTEXT_SOURCE": "mtp_fused",
            },
        )
        self.assertEqual(swa_ignores_ctx._origin_opts, [])

    def test_enable_fla_ops_sets_pythonpath_without_polluting_argv(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            scripts = root / "scripts/train"
            scripts.mkdir(parents=True)
            shutil.copy2(ROOT / "scripts/train/launch_parallel.sh", scripts / "launch_parallel.sh")
            python = root / ".venv/bin/python"
            python.parent.mkdir(parents=True)
            # Succeed on the import probe (`-c ...`) and print PYTHONPATH + argv on exec.
            python.write_text(
                "#!/usr/bin/env bash\n"
                "if [[ \"$1\" == \"-c\" ]]; then exit 0; fi\n"
                "printf 'PYTHONPATH=%s\\n' \"$PYTHONPATH\"\n"
                "printf '%s\\n' \"$@\"\n"
            )
            python.chmod(0o755)
            site_dir = str(root / "custom_fla_site")
            run = subprocess.run(
                [BASH, "scripts/train/launch_parallel.sh"],
                cwd=root,
                env={
                    "PATH": os.environ["PATH"],
                    "CONFIG_PATH": "config/dmtpcontext/dmtpcontext_qwen3_8_27b_4k.py",
                    "ENABLE_FLA_OPS": "1",
                    "FLA_SITE_DIR": site_dir,
                },
                check=True,
                capture_output=True,
                text=True,
            )
            lines = run.stdout.splitlines()
            self.assertEqual(lines[0], f"PYTHONPATH={site_dir}")
            self.assertEqual(lines[1:4], ["train.py", "--config", "config/dmtpcontext/dmtpcontext_qwen3_8_27b_4k.py"])

    def test_override_order_and_existing_key_validation(self):
        env = {"config_path": "unused.py", "DFLASH2_TOP_K": "8", "DEEPSPEC_OPT__MODEL__TOP_K": "12",
               "TRAIN_OPTS": "model.top_k=14"}
        cfg = self.launch("launch_parallel.sh", env, "--config", RECIPE, "--opts", "model.top_k=15")
        self.assertEqual(cfg.model.top_k, 15)
        self.assertEqual(cfg._origin_opts, ["model.top_k=8", "model.top_k=12", "model.top_k=14", "model.top_k=15"])
        with self.assertRaisesRegex(KeyError, "model.unknown"):
            self.launch("launch_parallel.sh", {"config_path": RECIPE, "DEEPSPEC_OPT__MODEL__UNKNOWN": "1"})

    def test_dflash2_aliases_are_scoped_to_selected_recipe(self):
        env = {"CONFIG_PATH": RECIPE, "TOP_K": "3", "LOSS_DECAY_GAMMA": "99"}
        cfg = self.launch("launch_parallel.sh", env)
        self.assertEqual((cfg.model.top_k, cfg.model.loss_decay_gamma), (16, 4.0))
        self.assertEqual(cfg.model.position_weighting, "fixed_exp")
        self.assertEqual(cfg._origin_opts, [])
        env.update(DFLASH2_TOP_K="7", DFLASH2_LOSS_DECAY_GAMMA="55")
        cfg = self.launch("launch_parallel.sh", env, "--config", "config/dspark/dspark_qwen3_8_27b_4k.py")
        self.assertEqual(cfg._origin_opts, [])
        self.assertNotIn("top_k", cfg.model)
