# 2026-11-30 Qwen3.8-27B 混合训练 JSONL 制作

本次交付为 [processed_data/train.jsonl](../processed_data/train.jsonl)，共 1,884,726 行，34,695,355,526 字节。按样本自然比例混合，随机种子为 42。交付保留完整对话。正式训练前需另行制作 target cache，在与目标模型匹配的配置中设置 `data.max_length=131072` 或传入 `--opts data.max_length=131072`。

## 环境与来源

- 项目根目录的 `.venv` 由 uv 创建，Python 3.12.3，按 `requirements.txt` 安装。已验证 PyTorch 2.9.1+cu128、Transformers 5.10.2、8 张可见 GPU、CUDA 张量运算和训练入口导入，`uv pip check` 通过。
- Thinking 从 `git@hf.co:datasets/fudan-generative-ai/PerfectBlend-Qwen3.8-27B-Thinking` 经 SSH 和 Git LFS 下载到 `/extra_panyu/hf/data/datasets/fudan-generative-ai/PerfectBlend-Qwen3.8-27B-Thinking`。版本 `6ae5a763bec89168a0b81b1d35b1aa352789faad`，JSONL 大小 32,976,892,984 字节，SHA-256 为 `993d5850f95bb6eb0b91746b7fa42620fde3d23f13fc3bf909c58fa55c6fe6d5`。
- Non-thinking 只读使用 `/extra_panyu/project/vllm/scripts/generated_data/mlabonne/open-perfectblend/Qwen3.8-27B-max131072-non_thinking/random4-seed42/group-01/non_thinking` 中 922 个 JSONL 分片，包含 pilot 分片。
- 两部分均用 `/extra_panyu/hf/model/Qwen/Qwen3.8-27B` 的本地 tokenizer 和聊天模板渲染，按整个对话计算长度。训练窗口为 131072 tokens，最低监督量为 14 tokens。

## 结果

| 模式 | 输入行 | 入选行 | 样本占比 | 128K 下监督 tokens | 监督占比 | 全长 P50 / P95 / P99 | 最长 | 超 128K |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| thinking | 1,417,675 | 1,417,650 | 75.22% | 8,334,762,240 | 95.06% | 888 / 30,043 / 57,473 | 208,841 | 595 |
| non_thinking | 471,138 | 467,076 | 24.78% | 432,693,115 | 4.94% | 815 / 3,035 / 7,325 | 68,418 | 0 |

- 混合前后按模式逐行核对样本数和监督 token 总数。两部分有 277,214 组完全相同的用户提问序列，未额外划分验证集，保留同题多答及原有采样频率。
- thinking 有 888,088 组不同的用户提问序列，按完整消息内容统计有 1,417,600 个不同对话。
- thinking 排除 `ambiguous_chat_delimiter` 共 11 条。
- thinking 排除 `empty_message` 共 14 条。
- non_thinking 有 392,919 组不同的用户提问序列，按完整消息内容统计有 465,400 个不同对话。
- non_thinking 排除 `ambiguous_chat_delimiter` 共 2 条。
- non_thinking 排除 `below_min_loss_tokens` 共 4,056 条。
- non_thinking 排除 `source_not_trainable` 共 4 条。
- thinking 超长行按最后一轮的 128K 边界统计：最后一轮尚未开始 0 条，尚未到最终回答 169 条，最终回答仅部分可见 426 条，最终回答全文可见 0 条。

## 转换与监督

1. 保留原始样本 ID、模式和对话。Thinking 保留每轮的 `reasoning_content` 和 `content`，用原生 thinking 模板渲染。某轮仅有最终回答时保留该回答。Non-thinking 拼接 `prompt` 历史与 `completion`，以原生 non-thinking 模板渲染，仅最后一轮生成的回答区间参与监督。
2. [解析器](../deepspec/data/parser.py) 读取新记录的 `enable_thinking` 和 `loss_last_turn_only`。带显式模式的记录由模型模板决定默认系统提示。旧格式沿用原有默认行为。阈值统计包含模板落在 assistant 掩码内的 token。
3. `num_tokens` 为未截断的完整序列长度，`supervised_tokens_128k` 为应用 128K 窗口后的监督 token 数。超过窗口但仍达到监督量要求的样本保留全文。空消息、源端标记不可训练、含会干扰角色边界识别的聊天分隔符、低于监督阈值等排除原因均写入对应目录的 `excluded.jsonl`，每条含原文件名、字节偏移、ID 和原因。
4. 每种模式抽取 64 行并加验最长一行。通过仓库 `preprocess_record` 检查分词 ID、长度与监督 token 数。另用多轮用例验证 thinking、non-thinking、仅最终回答、内嵌思考标记，以及旧格式行为。

## 复现

从仓库根目录运行。示例使用新的输出目录以保留本次产物。项目数据产物已加入 Git 忽略规则。

```bash
source .venv/bin/activate
tokenizer_dir='/extra_panyu/hf/model/Qwen/Qwen3.8-27B'
non_thinking_dir='/extra_panyu/project/vllm/scripts/generated_data/mlabonne/open-perfectblend/Qwen3.8-27B-max131072-non_thinking/random4-seed42/group-01/non_thinking'
thinking_file='/extra_panyu/hf/data/datasets/fudan-generative-ai/PerfectBlend-Qwen3.8-27B-Thinking/perfectblend_qwen3.8-27b-thinking-xhigh-sampling_regen.jsonl'
python scripts/data/prepare_perfectblend_jsonl.py scan --mode non_thinking --source "$non_thinking_dir" --tokenizer "$tokenizer_dir" --output processed_data/rebuild
python scripts/data/prepare_perfectblend_jsonl.py scan --mode thinking --source "$thinking_file" --tokenizer "$tokenizer_dir" --output processed_data/rebuild
python scripts/data/prepare_perfectblend_jsonl.py mix --seed 42 --output processed_data/rebuild
```

模式级数据和排除清单位于 `processed_data/thinking/`、`processed_data/non_thinking/`。混合统计见 [summary.json](../processed_data/summary.json)，超长样本抽查见 [length_audit.json](../processed_data/length_audit.json)。本次没有生成隐藏状态缓存或启动训练。
