# DeepSpec

DeepSpec is a full-stack codebase for training and evaluating draft models for speculative decoding. It contains data preparation utilities, draft model implementations, training code, and evaluation scripts.

## Environment

Install the Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Data preparation additionally requires an inference engine to serve the target model when regenerating answers; see [scripts/data/README.md](./scripts/data/README.md) for details.

## Workflow

Run the stages in order — each stage's output feeds the next:

1. **Data Preparation** — download prompts and regenerate target answers. Cached training also requires building the target cache.
2. **Training** — train a draft model against target outputs computed online or read from a prepared cache.
3. **Evaluation** — measure speculative-decoding acceptance on benchmark tasks.

## Data Preparation

See [scripts/data/README.md](./scripts/data/README.md) for the step-by-step data pipeline:

1. download and split training data,
2. regenerate answers,
3. for offline training, prepare the target cache (storage warning: this can be very large — roughly 38 TB for the default `Qwen/Qwen3-4B` setting).

## Training

```bash
bash scripts/train/train.sh
```

`train.sh` launches `train.py`, which spawns one worker per visible GPU. Select the algorithm and target model by pointing `config_path` at one of the configs under [config/](./config/) (e.g. `config/dspark/dspark_qwen3_4b.py`); see the script header for the full list of configs, how to override `config_path` / `target_cache_dir`, and how to use `--opts` to override individual config fields. Checkpoints are written to `~/checkpoints/<project_name>/<exp_name>/step_*`.

Hardware: the default configs and scripts assume a single node with 8 GPUs. For fewer GPUs, reduce `CUDA_VISIBLE_DEVICES`.


### DSpark with Qwen3.8-27B

The [Qwen3.8-27B configuration](./config/dspark/dspark_qwen3_8_27b.py) trains a
five-layer DSpark draft against the checkpoint's 64-layer text decoder. The
target verifies proposals using its ordinary LM head. Its native MTP weights
are unused. For partially accepted proposals, evaluation restores the linear
attention states and replays the accepted prefix.

Training reads `processed_data/train.jsonl` by default. Each rank keeps a frozen
BF16 target text decoder on its GPU. For each microbatch it computes the five
selected layer outputs and the final hidden state under `no_grad`, then trains
DSpark on those tensors. The JSONL reader saves a small line-offset index.
Hidden states stay in device memory and are recomputed on later epochs.
Checkpoints contain the draft and optimizer state. On Qwen3.8 the PyTorch
fallback for linear attention processes up to 8192 tokens at a time and carries
its recurrent state across segments. Full-attention layers see the entire context.

```bash
source .venv/bin/activate
config_path=config/dspark/dspark_qwen3_8_27b.py bash scripts/train/train.sh \
    --opts "model.target_model_name_or_path=/extra_panyu/hf/model/Qwen/Qwen3.8-27B"
```

The online recipe uses a 131072-token window, up to 128 anchors per sample,
and one sample per GPU per microbatch. A sample below
`data.min_loss_tokens` (default 14) after truncation contributes zero loss and keeps its sampler
slot on every rank. Use the same JSONL and preprocessing settings when resuming.
Online runs use the experiment name `dspark_block7_qwen3_8_27b_online`.
To train from an existing offline cache, set `target_cache_dir` explicitly.
To resume a cached run, also supply its original `exp_name`.

The [DMTP7 recipe](./config/dmtp7/dmtp7_qwen3_8_27b.py) uses the same Qwen target,
online data, 128K window and 128 sampled anchors. Each context row combines teacher
features with its known successor token. The five draft layers use DSpark full
attention and separate attention and FFN slot convolutions. On the GPU training host, run

```bash
config_path=config/dmtp7/dmtp7_qwen3_8_27b.py bash scripts/train/train.sh
```

The [DMTP7 4K recipe](./config/dmtp7/dmtp7_qwen3_8_27b_4k.py) reads
`processed_data/4k/train.jsonl`, uses up to 512 anchors per sample, and trains for
10 epochs with the DMTP7 slot losses. Full-model compilation is disabled by default.
Run this command once per node.

```bash
./scripts/train/launch_parallel.sh --config config/dmtp7/dmtp7_qwen3_8_27b_4k.py \
    --opts model.target_model_name_or_path=/extra_panyu/hf/model/Qwen/Qwen3.8-27B \
    --opts project_name=/extra_panyu/exp/DeepSpec
```

Its experiment directory is `/extra_panyu/exp/DeepSpec/dmtp7_qwen3_8_27b_online_4k_a512/`.

Set `DMTP_SANDWICH_NORM=1` to apply a trainable RMSNorm after each attention and
FFN output convolution, before residual addition. Both DMTP7 recipes default to
`0` (off). Both training launchers accept the variable; an explicit
`--opts model.sandwich_norm=false` takes precedence. Enabling it appends
`_sandwich` to the recipe's default experiment name.

```bash
DMTP_SANDWICH_NORM=1 bash scripts/train/launch_parallel.sh --config config/dmtp7/dmtp7_qwen3_8_27b_4k.py
```

Set `DMTP_SLOT_INPUT_NORM=1` to apply one shared, trainable RMSNorm to all seven
draft slot inputs before the first layer. Its weight starts at `0.002`. Both
DMTP7 recipes default to off. This flag can be combined with `DMTP_SANDWICH_NORM`.
Enabling it appends `_slot_input_norm` to the default experiment name. When
setting `EXP_NAME` explicitly, use a separate name for each architecture.

Both DMTP7 recipes accept `DMTP7_LAYOUT`. With anchor at position `d`, all
three layouts seed slot 0 by fusing the target features at `d-1` with the
anchor token embedding. They supervise that slot on token `d+1`.

| Layout | Visible context | Slot 0 RoPE position |
| --- | --- | --- |
| `original` (default) | Fused rows through `d-1` | `d` |
| `predecessor` | Fused rows through `d-2` | `d-1` |
| `hidden` | Projected target hidden states through `d-1` | `d` |

Subsequent slots advance one position each. Nondefault layouts append their name
to the default experiment name. Use the same layout when resuming a checkpoint.

Both DMTP7 recipes accept `DMTP7_USE_SELECTOR=1` to train and sample all seven slots
with the DFlash2 top-K candidate selector. The default (`0`) uses the existing
DMTP7 Markov and confidence heads and per-slot CE/TV weights. Selector mode uses
four loss coefficients and appends `_selector` to the default experiment name.
Use a separate `EXP_NAME` when switching modes with an explicit experiment name.

```bash
DMTP7_USE_SELECTOR=1 DMTP7_TOP_K=16 DMTP7_SELECTOR_RANK=256 \
DMTP7_DRAFT_CE_WEIGHT=0.1 DMTP7_DRAFT_TV_WEIGHT=1.8 \
DMTP7_SELECTOR_CE_WEIGHT=1.0 DMTP7_SELECTOR_TV_WEIGHT=0.0 \
bash scripts/train/launch_parallel.sh --config config/dmtp7/dmtp7_qwen3_8_27b_4k.py
```

The example shows the selector-mode defaults. Draft CE/TV use the full vocabulary;
selector CE/TV use the candidate set. `DMTP7_SELECTOR_MISS_POLICY` accepts
`replace` (default) or `strict`. `DMTP7_POSITION_WEIGHTING` accepts `fixed_exp`
(default, `DMTP7_LOSS_DECAY_GAMMA=4.0`) or `dpace` (`DMTP7_DPACE_ALPHA=0.5`).

Evaluate the saved draft with `eval.py --target_name_or_path ... --draft_name_or_path ...`.
See the [migration and validation record](./dev_record/2026-12-01-dmtp7-qwen3_8-27b.md).

The [4K recipe](./config/dspark/dspark_qwen3_8_27b_4k.py) uses the Qwen3-14B
training settings, including up to 512 anchors per sample and 10 epochs. It trains
on `processed_data/4k/train.jsonl` in the `dspark_block7_qwen3_8_27b_online_4k_a512`
experiment directory. To recreate
the subset from the mixed JSONL, select complete conversations by their stored
Qwen tokenizer length:

```bash
python scripts/data/filter_perfectblend_by_length.py --source processed_data/train.jsonl \
    --output processed_data/4k --max-tokens 4096
```

Launch the 4K job from the repository root:

```bash
./scripts/train/launch_parallel.sh --config config/dspark/dspark_qwen3_8_27b_4k.py \
    --opts model.target_model_name_or_path=/extra_panyu/hf/model/Qwen/Qwen3.8-27B \
    --opts project_name=/extra_panyu/exp/DeepSpec
```

The launcher uses the repository's `.venv`. Select a recipe with `--config`
or `config_path`; model and output paths come from the recipe and its `--opts`
overrides. The command above writes checkpoints and TensorBoard events under `/extra_panyu/exp/DeepSpec/dspark_block7_qwen3_8_27b_online_4k_a512/`.
For a cluster job with an environment-variable configuration, set these values
in the job environment (or export them in the shell):

```bash
export config_path=/extra_panyu/project/DeepSpec/config/mtp7/mtp7_qwen3_8_27b_4k.py
export MODEL_PATH=/extra_panyu/hf/model/Qwen/Qwen3.8-27B
export OUTPUT_DIR=/extra_panyu/exp/DeepSpec
export EXP_NAME=mtp7_4k_run1
export SAVE_STEPS=500
# Optional peak learning rate for a new run
export LR=0.0003
```

Use the following job command:

```bash
bash /extra_panyu/project/DeepSpec/scripts/train/launch_parallel.sh
```

With this absolute output path, checkpoints and TensorBoard events go to
`$OUTPUT_DIR/$EXP_NAME/`. `SAVE_STEPS` sets the checkpoint interval in optimizer
steps. Optionally set `MAX_TRAIN_STEPS` to the total optimizer step limit.
On resume, the optimizer and scheduler restore the learning rate from the checkpoint.
Unset overrides use the recipe defaults. Explicit command-line options take
precedence over environment values.

`launch_parallel.sh` also accepts `CONFIG_PATH` and individual recipe overrides
as `DEEPSPEC_OPT__<SECTION>__<FIELD>`. Use double underscores for dots in
the config path and YAML syntax for the value. For example,
`DEEPSPEC_OPT__TRAIN__TORCH_COMPILE=false` sets `train.torch_compile`,
and `DEEPSPEC_OPT__SEED=42` overrides the top-level seed. Field-specific
variables take precedence over short aliases such as `LR` and `DFLASH2_TOP_K`.
`TRAIN_OPTS` accepts one literal `key=value` override per line, including
case-sensitive keys. It takes precedence over field-specific variables.
Command-line arguments have highest priority.

Both launchers apply the following aliases only to recipes using the DFlash2
trainer. Existing jobs using the old short names should add the `DFLASH2_`
prefix. The supported names are `DFLASH2_DRAFT_CE_WEIGHT`,
`DFLASH2_DRAFT_TV_WEIGHT`, `DFLASH2_SELECTOR_CE_WEIGHT`, `DFLASH2_SELECTOR_TV_WEIGHT`,
`DFLASH2_POSITION_WEIGHTING`, `DFLASH2_DPACE_ALPHA`, `DFLASH2_LOSS_DECAY_GAMMA`,
`DFLASH2_SELECTOR_MISS_POLICY`, and `DFLASH2_TOP_K`. The 4K recipe weights full-vocabulary
draft CE by 0.1 and standard TV by 1.8, equivalent to DSpark's 0.1 CE + 0.9 L1.
This example launches the 27B recipe
using only environment variables.

```bash
export CONFIG_PATH=config/dflash2/dflash2_qwen3_8_27b_4k.py
export DFLASH2_POSITION_WEIGHTING=dpace DFLASH2_SELECTOR_TV_WEIGHT=0.5 DFLASH2_SELECTOR_MISS_POLICY=strict DFLASH2_TOP_K=16
export DEEPSPEC_OPT__MODEL__TARGET_LAYER_IDS='[1, 16, 31, 46, 61]'
export DEEPSPEC_OPT__TRAIN__GLOBAL_BATCH_SIZE=512
bash scripts/train/launch_parallel.sh
```

For multi-node training, run it once on each node. Set `HOST_NUM` to the number
of nodes, `NODE_RANK` to each node's zero-based index, and `MASTER_ADDR` to
node 0's reachable address. All nodes use the same `MASTER_PORT` (default 6000)
and number of visible GPUs. The launcher respects `CUDA_VISIBLE_DEVICES`; when
unset it selects `HOST_GPU_NUM` devices (default 8).

To resume a `no_shard` run on fewer GPUs, wait for the checkpoint save to
finish, stop the old job and relaunch with the same `OUTPUT_DIR`, `EXP_NAME`,
data and training recipe. Set the cluster variables for the new node count.
With a global batch of 512 and one sample per GPU, moving from 32 to 16 GPUs
automatically changes gradient accumulation from 16 to 32. Training restores
the optimizer and learning rate and continues from the same global sample
offset. Each surviving rank restores its own RNG state; random anchor samples
and subsequent losses can differ after resizing. Older checkpoints use their
saved `train_config.py` to verify the original batch size and sharding mode.

DSpark, DMTP7 and MTP7 log `train/accept_rate@0` through `@6` and
`train/tv_loss@0` through `@6` for seven-position drafts. Slot 0 is the
first prediction. All three also log mean cross-entropy per prediction as
`train/ce@1` through `train/ce@7`, using valid token counts across microbatches
and ranks before any position weighting. `ce@1` corresponds to `accept_rate@0`.
TV is half the L1 distance between draft and teacher
probabilities. The acceptance metric averages `1 - TV` at valid training
positions. Both use token counts across microbatches and ranks, before any
training loss weights. A slot with zero valid tokens in the logging window
reports zero for both metrics. MTP7 also retains its one-based `train/tv@1`
through `@7` tags.

To evaluate, give `eval.py` the same target and the saved DSpark checkpoint.
Add `--enable-thinking` to evaluate prompts using the thinking template.

## Evaluation

```bash
bash scripts/eval/eval.sh
```

`eval.sh` runs `eval.py` against a trained draft checkpoint over the speculative-decoding benchmarks in [eval_datasets/](./eval_datasets/) (gsm8k, math500, aime25, humaneval, mbpp, livecodebench, mt-bench, alpaca, arena-hard-v2). Set:

- `target_name_or_path` — the target model the draft was trained against (e.g. `Qwen/Qwen3-4B`),
- `draft_name_or_path` — the draft checkpoint, e.g. `~/checkpoints/deepspec/dspark_block7_qwen3_4b/step_latest`, or one of the Hugging Face repo IDs listed in [Released Checkpoints](#released-checkpoints).

### Released Checkpoints

The checkpoints below are the ones used for Table 1 in the [paper](https://arxiv.org/abs/2607.05147). Each checkpoint was trained on [open-perfectblend](https://huggingface.co/datasets/mlabonne/open-perfectblend) data generated by its corresponding target model in non-thinking mode, and is the direct output of the corresponding training configuration under [config/](./config/).


| Algorithm | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` | `Qwen/Qwen3-14B` | `google/gemma-4-12B-it` |
| --- | --- | --- | --- | --- |
| Eagle3 | [deepseek-ai/eagle3_qwen3_4b_ttt7](https://huggingface.co/deepseek-ai/eagle3_qwen3_4b_ttt7) | [deepseek-ai/eagle3_qwen3_8b_ttt7](https://huggingface.co/deepseek-ai/eagle3_qwen3_8b_ttt7) | [deepseek-ai/eagle3_qwen3_14b_ttt7](https://huggingface.co/deepseek-ai/eagle3_qwen3_14b_ttt7) | [deepseek-ai/eagle3_gemma4_12b_ttt7](https://huggingface.co/deepseek-ai/eagle3_gemma4_12b_ttt7) |
| DFlash | [deepseek-ai/dflash_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dflash_qwen3_4b_block7) | [deepseek-ai/dflash_qwen3_8b_block7](https://huggingface.co/deepseek-ai/dflash_qwen3_8b_block7) | [deepseek-ai/dflash_qwen3_14b_block7](https://huggingface.co/deepseek-ai/dflash_qwen3_14b_block7) | [deepseek-ai/dflash_gemma4_12b_block7](https://huggingface.co/deepseek-ai/dflash_gemma4_12b_block7) |
| DSpark | [deepseek-ai/dspark_qwen3_4b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_4b_block7) | [deepseek-ai/dspark_qwen3_8b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_8b_block7) | [deepseek-ai/dspark_qwen3_14b_block7](https://huggingface.co/deepseek-ai/dspark_qwen3_14b_block7) | [deepseek-ai/dspark_gemma4_12b_block7](https://huggingface.co/deepseek-ai/dspark_gemma4_12b_block7) |

> [!IMPORTANT]
> If you cite these results in a new paper, align your setup with the training settings in this repository; otherwise, the comparison is not meaningful. For domain-specific use, fine-tune the draft model again for better results, especially if the target model is expected to run in thinking mode.

## Supported Algorithms

Currently, DeepSpec includes three draft models: [DSpark](https://arxiv.org/abs/2607.05147), [DFlash](https://arxiv.org/abs/2602.06036) and [Eagle3](https://arxiv.org/abs/2503.01840).

## License

DeepSpec is released under the [MIT License](./LICENSE). It includes code adapted
from third-party projects under their own licenses; see [NOTICE](./NOTICE) for the
full attribution.

## Acknowledgements

DeepSpec builds on the ideas and code of several excellent open-source projects:

- [SpecForge](https://github.com/sgl-project/SpecForge) (Apache-2.0) — the overall training framework and Eagle3 implementation; portions of the Eagle3 modeling, loss, optimizer, attention, and evaluation code are adapted from it. Adapted files carry an in-file attribution comment, and the full notice is recorded in [NOTICE](./NOTICE).
- [DFlash](https://github.com/z-lab/dflash) (MIT) — the DFlash draft-model design and training recipe.
- [Qwen3](https://github.com/QwenLM/Qwen3) and [Gemma](https://github.com/google-deepmind/gemma) — the target model families supported in this repo.

We thank the authors and maintainers of these projects. Contributions of new algorithms are welcome.

## Citation

```bibtex
@misc{cheng2026dsparkconfidencescheduledspeculativedecoding,
      title={DSpark: Confidence-Scheduled Speculative Decoding with Semi-Autoregressive Generation}, 
      author={Xin Cheng and Xingkai Yu and Chenze Shao and Jiashi Li and Yunfan Xiong and Yi Qian and Jiaqi Zhu and Shirong Ma and Xiaokang Zhang and Jiasheng Ye and Qinyu Chen and Chengqi Deng and Jiping Yu and Damai Dai and Zhengyan Zhang and Yixuan Wei and Yixuan Tan and Wenkai Yang and Runxin Xu and Yu Wu and Zhean Xu and Xuanyu Wang and Muyang Chen and Rui Tian and Xiao Bi and Zhewen Hao and Shaoyuan Chen and Huanqi Cao and Wentao Zhang and Anyi Xu and Huishuai Zhang and Dongyan Zhao and Wenfeng Liang},
      year={2026},
      eprint={2607.05147},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2607.05147}, 
}
```
