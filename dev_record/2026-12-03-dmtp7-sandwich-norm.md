# DMTP7 可选 sandwich norm

Qwen3.8-27B 的 4K 和 128K DMTP7 配置均增加 `model.sandwich_norm`，默认关闭。在原有 attention 和 FFN 的 pre-norm 基础上，每个草稿层可以启用两个独立、可训练的 RMSNorm。顺序与 PanGu 的 `pangu_transformer_layer.py` 一致：分支计算完成后执行 slot 后卷积，再对卷积结果做 RMSNorm，最后加回残差。两个 RMSNorm 的权重初值分别取自 PanGu DMTP7 SFT 配方中的 attention 系数 0.04364 和 FFN 系数 0.03086，epsilon 沿用草稿的 Qwen 配置。

```bash
DMTP_SANDWICH_NORM=1 bash scripts/train/launch_parallel.sh --config config/dmtp7/dmtp7_qwen3_8_27b_4k.py
```

`train.sh` 也支持同一变量。`1` 或 `true` 开启，`0` 或 `false` 关闭。两个入口均将其传入配置覆盖参数，显式命令行设置优先。开启时，配方默认实验名追加 `_sandwich`，自定义实验名沿用调用方的值。检查点保存该开关和训练后的 norm 权重。旧检查点缺少开关时按关闭加载；续训时若设置与检查点不同，会在恢复优化器之前提示选择匹配的配置或实验名。

CPU 小模型验证覆盖卷积与归一化的顺序、两个权重的梯度、BF16 编译前向与反传、旧结构权重兼容、保存恢复，以及两种设置下训练与增量推理输出对齐。已用 Bash 检查两个启动脚本的参数传递和覆盖顺序。完整测试共 27 项，23 项通过，3 项因缺少 CUDA 跳过，1 项分布式指标测试因 Windows Gloo 无法创建设备而报错。未实跑 27B GPU 训练。
