# Qwen3.8-27B 原生 MTP 与六步并行 draft 训练

迁移基于 DeepSpec `99dead4`，在独立 worktree `/extra_panyu/project/DeepSpec-dmtp` 的 `dmtp_mtp_first` 分支开发。模型结构参照本地 SpecForge PR #1279 的 `e9091649`，推理契约参照 sglang-dmtp 的 `22dd0b1839`。worktree 有独立的 uv 环境，通过符号链接读取原有 4K JSONL。

## 一次训练前向

1. 冻结的 Qwen 主干在线提供第 5、19、33、47、61 层输出及 final norm 后的 hidden。序列内做一次原生 MTP 的因果前向，行 `a` 使用 `x[a]`、主干 `hidden[a-1]` 和位置 `a-1`，得到预测 `x[a+1]` 的 post-norm hidden。
2. 每条样本最多随机选 512 个 anchor，要求 `a >= 1` 且 A、T1、T2 三个连续位置均有监督。8 个输入为 `[A, T1, MASK, MASK, MASK, MASK, MASK, MASK]`，训练时 T1 取样本真值。仅在 T1 的 embedding 上加 `up(SiLU(down(RMS(h_mtp))))`。RMS 无可学习参数，rank 为 256，up 零初始化，默认配方的 mask ID 为 248063。
3. 五层 draft 与候选 selector 按 DeepSpec DFlash2 的初始化规则从头训练。两者使用相同的 Qwen GQA、RoPE、分组卷积和 FlexAttention。对于 Qwen3.8-27B，Q 头数为 24，KV 头数为 4，head dim 为 256。每块可见 anchor 之前的完整上下文 `[0, a)`，块内双向可见，各块互相隔离。
4. T2–T7 的标签为 `x[a+2:a+8]`，teacher 分布和 selector 的前驱 token 对应 `a+1` 至 `a+6`。监督遇到序列末尾或 loss mask 缺口即截断。标准 TV 是概率差的 L1 的一半。总 loss 沿用 DeepSpec DFlash2 的加权均值，系数为 draft CE 0.1、draft TV 1.8、selector CE 1.0、selector TV 0。默认使用 top-16、replace 和六个位置的固定指数权重 `exp(-i/4)`，其中 T2 对应 `i=0`。
5. T1 只记录原生 MTP 指标。DMTP 两套配方的有效 anchor 计数和采样均要求 T2 有标签；T3–T7 按实际可用的连续标签逐步计入 loss。TensorBoard 的 `ce@1..7` 以及 `tv_loss@0..6`、`accept_rate@0..6` 均按实际预测位置排列。`accept_rate` 是单位置分布重叠度 `1-TV`。端到端推理接受长度需用采样实测。

## 启动与导出

在这台机器上使用以下命令。示例将 checkpoint 和 TensorBoard 事件写入同一实验目录，每 100 步保存一次。复用同一实验名会从最近的完整训练 checkpoint 恢复，续训时只需保留主干和训练 checkpoint。

```bash
export OUTPUT_DIR=/extra_panyu/exp/DeepSpec
export SAVE_STEPS=100
export CONFIG_PATH=config/dmtp/dmtp_qwen3_8_27b_4k.py
export MODEL_PATH=/extra_panyu/hf/model/Qwen/Qwen3.8-27B
unset DEEPSPEC_OPT__MODEL__DRAFT_INIT_PATH
export EXP_NAME=dmtp_qwen3_8_27b_4k_run1
# 以下四项是默认值，需要调整时覆盖对应变量。
export DMTP_DRAFT_CE_WEIGHT=0.1
export DMTP_DRAFT_TV_WEIGHT=1.8
export DMTP_SELECTOR_CE_WEIGHT=1.0
export DMTP_SELECTOR_TV_WEIGHT=0.0
bash /extra_panyu/project/DeepSpec/scripts/train/launch_parallel.sh
```

这些系数作用于 T2–T7。由于 TV 等于 L1 的一半，默认 draft 系数相当于 DSpark 的 0.1 × CE + 0.9 × L1。若希望使用 0.1 × CE + 0.9 × TV，设置 `DMTP_DRAFT_TV_WEIGHT=0.9`。其余可覆盖项为 `DMTP_POSITION_WEIGHTING`、`DMTP_DPACE_ALPHA`、`DMTP_LOSS_DECAY_GAMMA`、`DMTP_SELECTOR_MISS_POLICY` 和 `DMTP_TOP_K`。DFlash2 配置继续使用 `DFLASH2_` 前缀。

训练 checkpoint 使用仓库的 resume 格式。两种 attention 配方各用独立实验目录。原 IncoAI 实验可用 `config/dmtp/dmtp_qwen3_8_27b_incoai_4k.py` 续训，首次热启动时可指定 `DEEPSPEC_OPT__MODEL__DRAFT_INIT_PATH`。下方导出命令适用于 IncoAI 配方。当前 sglang-dmtp 的 27B 适配器要求 128 维 head 和 2048-token 窗口，默认 DeepSpec 对比配方需要另行适配服务端。导出命令只读训练 checkpoint，目标目录须为新路径。

```bash
cd /extra_panyu/project/DeepSpec
.venv/bin/python -m deepspec.modeling.dmtp_residual.export "$TRAIN_CKPT" "$SERVING_DRAFT"
```

导出物包含卷积、selector、T1 残差以及其他 draft 权重。SGLang 从配套主模型绑定 token embedding、LM head 和原生 MTP。部署时将 `DRAFT_MODEL` 指向导出目录，将 `TARGET_MODEL` 指向包含原生 MTP 的主模型。

## 早期 IncoAI 热启动配方验证记录

- 单卡 L20X，BF16，在线 27B 主干，全局 batch 1，512 anchors。使用完整 4K 训练集索引，前两步 loss 为 1.7201、5.1482。从第二步 checkpoint 恢复到第三步，loss 为 4.9391。TensorBoard 中各步的 CE、TV、接受率以及总 loss 均有记录。
- 使用同一份 4K JSONL 中的 thinking 样本 818475 单独验证长度边界。经训练 collator 编码为 4096 tokens，其中 3852 个有监督。两次均采到 512 个 anchor，首步 loss 2.1693，从 step_1 续训到 step_2 的 loss 为 6.2520。续训时将 DFlash2 初始化路径设置为不存在的路径，确认只从训练 checkpoint 取 draft 权重。全局 batch 1 的短测用于验证训练链路，无法据此评估收敛。
- 使用真实权重对照 SpecForge。原生 MTP predictor 的 FP32 对照最大绝对误差约 0.00001。在固定 BF16 输入上，采用 FP32 RoPE 后通过 `atol=0.05, rtol=0.02` 的逐元素校验。已训练 draft 的五层输出在短序列 FP32 双 anchor 对照中的最大绝对误差约 0.000057。
- 导出的 83 个张量通过本地 sglang-dmtp 的配置及权重契约检查，并核对公开 draft 与 conditioner 的形状。测试环境缺少 SGLang 的运行时依赖，尚未验证实际服务生成、接受长度或吞吐。
- 完整仓库测试共 43 项，通过 43 项。最终 4096 样本的训练 checkpoint 位于 `/tmp/deepspec-dmtp-verify-1207/full_4096/step_2`。对应的 SGLang draft 导出与验证日志位于工作目录的 `logs/dmtp_verification/`。

## DeepSpec DFlash2 对比配方验证记录

- 比较两个默认配方的 model、data、logging、seed 和除 trainer 类以外的全部 train 配置，逐项相等。同种子的微型模型中，所有共有参数及 4095 位置的 BF16 RoPE 输出逐项相等。完整仓库测试通过 46 项。
- 单卡 L20X 使用 Qwen3.8-27B 和同一条真实 4096-token 样本进行两步更新，global batch 为 1，loss 分别为 9.1506 和 11.2736。该短测验证前向、反向和 checkpoint 保存，不能据此判断收敛或接受率。
- 使用实际旧 checkpoint 的配置验证了两种续训入口。IncoAI 配方恢复 32/8/128 的头配置及 2048-token 窗口，默认对比配方在加载权重前会提示使用匹配的配方或新实验名。

默认从头训练配方的 T1 残差已采用 SiLU。激活类型写入 checkpoint 配置。续训早期缺少该字段的 checkpoint 时按原线性残差恢复，IncoAI 热启动配方继续使用线性残差。上面的两步 27B 短测数据来自改用 SiLU 之前。

## 新版 DMTP 默认配方的八卡训练速度

单机 8×L20X，Qwen3.8-27B 在线主干，4K JSONL，seed 42。使用原生 MTP 和 SiLU 残差，512 anchors，固定指数位置权重（gamma 4），draft CE/TV 系数为 0.1/1.8，selector CE/TV 系数为 1/0。每卡微批次 1，累积 64 次，全局 batch 512，保留 10 轮学习率调度，每步记录指标。预热后执行 4 次优化器更新，共 2,048 条样本。仅运行新版 DMTP，其余数据来自历史逐卡计时文件。

| 模型 | 第 2～4 步平均秒/步 | 输入 tokens/s | 每轮 2,862 步估算小时 |
| --- | ---: | ---: | ---: |
| DFlash2 优化版（D-PACE，selector TV 系数 1） | 47.12 | 10,190 | 37.46 |
| 新版 DMTP（默认配置） | 50.95 | 9,423 | 40.51 |
| MTP7 优化版 | 52.21 | 9,195 | 41.51 |
| DSpark | 53.01 | 9,058 | 42.14 |
| 旧架构 DMTP7 优化版（带卷积） | 55.83 | 8,599 | 44.39 |

新版 DMTP 四步分别为 54.19、54.21、50.21、48.44 秒，loss 分别为 8.7147、9.8037、9.0463、8.5906。八个 rank 均完成四次更新，单卡 PyTorch 峰值张量分配最高为 98.74 GiB。五组逐卡全部 256 个微批次的输入长度序列一致，后 3 步共 1,440,398 个输入 token。整轮估算不含启动、预热和 checkpoint 写盘。DFlash2 历史配方启用了 D-PACE 和 selector TV，此处比较包含配方差异。

本次逐卡计时、训练日志与 TensorBoard 事件保存在本机临时目录 `/tmp/deepspec-dmtp-only-6erXjo1O`。[DFlash2 和 MTP7 历史记录](./2026-12-05-dflash2-qwen3_8-27b.md) · [DSpark 和 DMTP7 历史记录](./2026-12-01-dmtp7-qwen3_8-27b.md)

## 与旧训练配方的兼容性

三位置 anchor 资格检查位于新版 DMTP，旧模型使用基线提交 `99dead4` 中的相邻双位置检查。RoPE 后将 Q/K 转回 V 的 dtype 仅在新版 DMTP 的原生 T1 predictor 和窗口配方的 FP32 RoPE 层启用。

对比 `99dead4` 与功能分支的四个旧配方（DSpark、DMTP7、DFlash2、MTP7）。固定随机种子，在 CPU 上分别以 FP32 和 BF16 运行微型模型，每组连续执行两次 AdamW 更新。逐步对比 loss、训练指标、参数梯度、更新后的模型状态与 PyTorch RNG 状态，16 组逐步结果均通过零容差校验。仓库完整回归测试 48 项通过。该对照覆盖单进程 eager 数值路径，未复现生产集群的多节点编译执行。

## 原生 T1 指标计算优化

新 DMTP 在 CUDA BF16/FP16 上将 T1 predictor 和 teacher 的 hidden 行合并为一次分块词表投影，再用现有 Triton 分块 CE/TV 计算三个 T1 指标。原生 MTP 前向、后六步训练 loss、指标频率和 anchor 选择沿用原配方。其他设备和精度使用 PyTorch 参考实现。

单张 L20X，随机 BF16 输入，hidden size 5120、词表 248320。预热后各测 12 次 GPU 耗时，取中位数。64、256、512 个 anchor 的 T1 指标耗时分别由 1.92、7.57、15.11 ms 降至 0.85、2.07、4.09 ms。

8×L20X 默认 4K 配方运行四次真实参数更新。与前次测速逐卡核对 2,048 条样本的输入长度序列；后 3 次更新共 1,440,398 个输入 token。四步耗时为 49.84、48.41、49.52、47.84 秒。按后 3 步均值比较：

| 实现 | 秒/步 | 输入 tokens/s | 估算小时/轮（2,862 步） | 峰值张量分配 GiB/卡 |
| --- | ---: | ---: | ---: | ---: |
| 优化前 | 50.95 | 9,423 | 40.51 | 98.74 |
| 优化后 | 48.59 | 9,881 | 38.63 | 98.74 |

两次短测的整步均值相差 4.64%，该差异包含运行间波动。36 个 TensorBoard 标量逐步核对，33 个完全相同（含总 loss 和 grad_norm）。三个 T1 标量的最大绝对差为 5.96e-8。整轮时间仅作外推，不含启动、预热和保存 checkpoint。本机原始日志位于 `/tmp/deepspec-dmtp-opt-kEeJJnmr`。
