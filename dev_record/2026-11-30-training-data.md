# 2026-11-30 训练与数据制作流程检查

本次检查核对了从原始对话到草稿模型检查点的四个阶段。数据格式转换已用单条样本验证。完整的 Qwen3-4B 目标缓存和 DSpark 训练仍待验证。

## 操作顺序与产物

以下路径以仓库根目录为起点，默认配置为 `config/dspark/dspark_qwen3_4b.py`。

| 阶段 | 操作与关键参数 | 默认产物 |
| --- | --- | --- |
| 切分数据 | `scripts/data/download_and_split.py` 下载 `mlabonne/open-perfectblend`。按种子 42 留出 5% 对话，留出集只写用户提问。 | `train_datasets/perfectblend_train.jsonl` 和 `eval_datasets/perfectblend.jsonl` |
| 生成答案 | `scripts/data/launch_sglang_server.sh` 默认启动 8 个服务。`scripts/data/generate_train_data.py` 用 Qwen3-4B 逐轮生成答案，关闭 thinking，每轮最多生成 4096 个 token。 | `train_datasets/qwen3_4b/perfectblend_train_regen.jsonl`，失败记录写入同目录的 `perfectblend_train_regen_error.jsonl` |
| 制作缓存 | 同卡运行时先停止生成服务。从仓库根目录用 `python -m scripts.data.prepare_target_cache` 启动，传入配置、再生成的训练文件和空输出目录。默认配置提取第 1、9、17、25、33 层及最后一层的隐藏状态。 | `~/.cache/deepspec/qwen3_4b_target_cache/` |
| 训练草稿模型 | `scripts/train/train.sh` 调用 `train.py`，每张可见 GPU 启动一个进程。默认使用 BF16，每卡微批次 1，全局批次 512，训练 10 个 epoch。 | `~/checkpoints/deepspec/dspark_block7_qwen3_4b/step_*` |

分阶段命令见[数据制作说明](../scripts/data/README.md)，默认超参数见[训练配置](../config/dspark/dspark_qwen3_4b.py)。

## 本次验证

- 69 个 Python 文件通过语法解析，4 个 Shell 脚本通过 `bash -n` 检查。
- 用一条含用户提问和助手回答的样本调用 JSONL 写出函数。训练行保留了样本 ID 和两条规范化消息，留出行只含用户提问，均与预期一致。
- 本机识别到 8 张 NVIDIA L20X。当前 Python 环境缺少 `transformers`、`datasets`、`openai` 和 `sglang`。已装 PyTorch 为 `2.7.0a0` 系列，仓库固定版本为 `2.9.1`。
- 检查时，默认缓存所在文件系统约有 3.1 TiB 可用，工作区所在文件系统约有 17 TiB 可用。仓库估算默认全量缓存约需 38 TB。默认路径下未发现训练集、目标缓存或最新检查点。

## 影响后续运行的问题

1. **中断恢复可能造成漏样或重复。** 答案生成脚本在并发请求完成时写盘，`--resume` 却按成功和失败的总行数跳过输入前缀。中断后应按输入样本 ID 核对成功、失败和缺失记录，再决定需要重新生成的样本。见[恢复逻辑](../scripts/data/generate_train_data.py)。
2. **生成服务和缓存制作会争用同一组 GPU。** 包装脚本打印停服提示后立即开始缓存制作。同卡运行时应分阶段执行，待生成服务释放显存后再启动缓存。见[数据制作脚本](../scripts/data/prepare_data.sh)。
3. **切换训练配置或 GPU 数量需要直接调用入口。** 训练包装脚本写死了 GPU 0–7 和配置路径。自定义运行时可设置 `CUDA_VISIBLE_DEVICES` 并调用 `python train.py --config …`，通过 `--opts` 指定缓存目录。见[训练启动脚本](../scripts/train/train.sh)。

后续验证宜先在依赖齐备的环境用小样本串通答案生成、缓存读取和一个优化步。小样本试跑需同步调小全局批次，使其不超过过滤后的样本数，并能被 GPU 数量与每卡微批次大小的乘积整除。见[训练批次计算](../deepspec/trainer/base_trainer.py)。
