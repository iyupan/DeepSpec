# DMTP7 可选 sandwich norm

Qwen3.8-27B 的 4K 和 128K DMTP7 配置均增加 `model.sandwich_norm`，默认关闭。在原有 attention 和 FFN 的 pre-norm 基础上，每个草稿层可以启用两个独立、可训练的 RMSNorm。顺序与 PanGu 的 `pangu_transformer_layer.py` 一致：分支计算完成后执行 slot 后卷积，再对卷积结果做 RMSNorm，最后加回残差。两个 RMSNorm 的权重初值分别取自 PanGu DMTP7 SFT 配方中的 attention 系数 0.04364 和 FFN 系数 0.03086，epsilon 沿用草稿的 Qwen 配置。

```bash
DMTP_SANDWICH_NORM=1 bash scripts/train/launch_parallel.sh --config config/dmtp7/dmtp7_qwen3_8_27b_4k.py
```

`train.sh` 也支持同一变量。`1` 或 `true` 开启，`0` 或 `false` 关闭。两个入口均将其传入配置覆盖参数，显式命令行设置优先。开启时，配方默认实验名追加 `_sandwich`，自定义实验名沿用调用方的值。检查点保存该开关和训练后的 norm 权重。旧检查点缺少开关时按关闭加载；续训时若设置与检查点不同，会在恢复优化器之前提示选择匹配的配置或实验名。

CPU 小模型验证覆盖卷积与归一化的顺序、两个权重的梯度、BF16 编译前向与反传、旧结构权重兼容、保存恢复，以及两种设置下训练与增量推理输出对齐。已用 Bash 检查两个启动脚本的参数传递和覆盖顺序。完整测试共 27 项，23 项通过，3 项因缺少 CUDA 跳过，1 项分布式指标测试因 Windows Gloo 无法创建设备而报错。未实跑 27B GPU 训练。

## 27B 单卡训练验证

在提交 `6ba88c9` 上，使用一张 NVIDIA L20X，经 `launch_parallel.sh` 运行 Qwen3.8-27B 的 DMTP7 4K 配方，设置 `DMTP_SANDWICH_NORM=1`。从 4K 训练集各取一条 thinking（3969 tokens）和 non-thinking（4039 tokens）样本。全局批次设为 1，完成两次 BF16 优化器更新，每步均采到 512 个有效 anchor。

两步 loss 分别为 3.2651 和 3.5759，裁剪前梯度范数分别为 23.25 和 4.9375。TensorBoard 中七个预测位置的 CE 和 TV 均为有限值。读取第 2 步保存的 draft checkpoint，确认配置开关为真，五层的 attention 和 FFN 共十个输出 RMSNorm 权重均为有限值，且每组均已偏离初值。训练进程正常退出。同一 Linux 环境下完整回归测试 27 项全部通过。

## 训练速度对照

在同一张 L20X 上顺序运行关闭和开启 sandwich norm 的 DMTP7 4K 配方。两次使用相同的 Qwen3.8-27B 主干、BF16、随机种子、学习率和四条训练样本（182、619、1526、4039 tokens）。每步四次微批累积，共 6366 个输入 token。关闭 CUDA 同步调试，每组运行 16 个优化器步，按 TensorBoard 墙钟时间统计第 5 至 16 步，覆盖在线主干前向、draft 前反向和参数更新，跳过断点写盘。关闭时平均 2.9184 秒/步、2181 输入 tokens/s；开启时平均 2.9879 秒/步、2131 输入 tokens/s。开启后每步多 69.5 毫秒（+2.38%），吞吐下降 2.33%。

共享实验目录中，`dmtp7_qwen3_8_27b_4k_record_lr2e-4_run1` 与 `dmtp7_qwen3_8_27b_4k_record_sandwich_run2` 从第 10 步结束到第 50 步结束分别为 16.3831 和 16.5217 秒/步，相差 0.85%。两次作业学习率不同，后者尚无可核对配置的 checkpoint，集群记录仅用于参考。

## 第 600 步的逐位置对照

选取峰值学习率同为 6e-4、全局批次同为 512 的 `record_run1`（关闭，16 卡）和 `record_sandwich_run2`（开启，32 卡）。第 501–600 步十个日志窗口的均值，slot 0 的 CE 从 1.354 升到 2.408、TV 从 0.230 升到 0.373；slot 1 的 CE 从 2.222 到 2.267、TV 从 0.355 到 0.365，slot 2 的 TV 分别为 0.4464 和 0.4465。

另用两份 step_600 checkpoint，在同一 GPU 对 4 条 thinking 和 4 条 non-thinking 训练样本做只读前向，每条固定相同的 512 个 anchor。首层中，开启组的 slot 0 输入、attention 更新和 FFN 更新的 RMS 分别为 2.135、0.0448、0.0326；slot 1–6 合并分别为 0.00358、0.0241、0.0229。关闭组的 slot 0 对应值为 2.214、0.690、5.801。单独把开启组进入第一层的 slot 0 输入乘以 0.25，保持权重、共享上下文和 anchor 固定，slot 0 的 CE 从 3.048 降至 2.996，TV 从 0.466 降至 0.443，slot 1–6 的 TV 最大绝对变化约 0.0012。关闭组在这些样本上 slot 0 的 CE 为 1.821，TV 为 0.317。该干预验证了残差相对尺度对当前 checkpoint 的影响；训练差距的其余来源未分解。

## 可选的共享输入 RMSNorm

DMTP7 的 4K 和 128K 配方可通过 `DMTP_SLOT_INPUT_NORM=1` 开启 `model.slot_input_norm`。训练和增量推理在 `_slot_inputs` 拼接七个位置后、第一层之前，逐位置应用同一个 RMSNorm，可训练权重初始化为 0.002。共享上下文仍使用原有的 `hidden_norm(fused)`。输入开关默认关闭，可与 `DMTP_SANDWICH_NORM` 独立组合。自动命名的实验会添加 `_slot_input_norm` 后缀；自定义实验名在变更架构后应指向新目录。旧断点缺失输入开关时按关闭处理。
