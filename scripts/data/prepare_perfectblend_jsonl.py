"""Produce mode-aware DeepSpec JSONL from the two Qwen3.8 PerfectBlend exports."""

import argparse
import contextlib
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

LIMIT = 131072
MIN_LOSS = 14
CHUNK_BYTES = 12 * 1024**2
MODES = ("non_thinking", "thinking")


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def digest(value):
    return hashlib.blake2b(pack(value), digest_size=16).hexdigest()


def chunks(source, mode):
    files = sorted(source.glob("*.jsonl")) if source.is_dir() else [source]
    if not files:
        raise ValueError(f"No JSONL at {source}")
    for path in files:
        size = path.stat().st_size
        with path.open("rb") as stream:
            start = 0
            while start < size:
                stream.seek(min(start + CHUNK_BYTES, size))
                stream.readline()
                end = stream.tell()
                yield mode, path, start, end
                start = end


def normalize(raw, mode):
    thinking = mode == "thinking"
    if thinking:
        if raw.get("status", "success") != "success":
            raise ValueError("generation_failed")
        messages = raw["conversations"]
        source_id = raw["id"]
    else:
        if raw.get("trainable") is not True:
            raise ValueError("source_not_trainable")
        if raw["mode"] != mode or len(raw["completion"]) != 1:
            raise ValueError("unexpected_completion")
        messages = raw["prompt"] + raw["completion"]
        source_id = raw["prompt_id"]
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("missing_assistant")
    cleaned = []
    users = []
    for m in messages:
        role, content = m["role"], m["content"]
        if role == "system" and not cleaned:
            pass
        elif role == "user" and (
            not cleaned or cleaned[-1]["role"] in ("system", "assistant")
        ):
            users.append(content)
        elif role != "assistant" or not cleaned or cleaned[-1]["role"] != "user":
            raise ValueError("unexpected_role_order")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("empty_message")
        message = {"role": role, "content": content}
        reasoning = m.get("reasoning_content")
        if reasoning:
            if not isinstance(reasoning, str):
                raise ValueError("invalid_reasoning")
            message["reasoning_content"] = reasoning
        if any(
            marker in text
            for text in (content, reasoning or "")
            for marker in ("<|im_start|>", "<|im_end|>")
        ):
            raise ValueError("ambiguous_chat_delimiter")
        if thinking and role == "assistant" and not (reasoning and reasoning.strip()):
            # Some valid assistant turns contain just the final response.
            # A tokenizer that inserts think tags needs inline traces split first.
            inline = content.lstrip()
            if inline.startswith("<think>") and "</think>" in inline:
                trace, final = inline[len("<think>") :].split("</think>", 1)
                if not final.strip():
                    raise ValueError("empty_final_answer")
                message["reasoning_content"] = trace
                message["content"] = final
        cleaned.append(message)
    row = {
        "id": source_id,
        "mode": mode,
        "enable_thinking": thinking,
        "loss_last_turn_only": not thinking,
        "conversations": cleaned,
    }
    if "source" in raw:
        row["source"] = raw["source"]
    return row, digest(users)


def measure(row):
    # Qwen3.8 starts every rendered assistant block with a special <think>
    # token, and ends it with the special im_end token and one newline.
    text = TOKENIZER.apply_chat_template(
        row["conversations"],
        tokenize=False,
        enable_thinking=row["enable_thinking"],
        add_generation_prompt=False,
    )
    ids = TOKENIZER.backend_tokenizer.encode(text, add_special_tokens=False).ids
    stop = min(LIMIT, len(ids))
    pos = 0
    spans = []
    while pos < len(ids):
        start = ids.index(IM_START, pos)
        end = ids.index(IM_END, start + 1)
        if ids[end + 1] != NEWLINE:
            raise RuntimeError("Unexpected Qwen turn boundary")
        pos = end + 2
        begin = start + len(HEADER)
        if ids[start:begin] == HEADER:
            if ids[begin] != THINK:
                raise RuntimeError("Unexpected Qwen assistant header")
            spans.append((begin, pos))
    if len(spans) != sum(m["role"] == "assistant" for m in row["conversations"]):
        raise RuntimeError("Assistant messages lost during rendering")
    if row["loss_last_turn_only"]:
        spans = spans[-1:]
    supervised = sum(max(0, min(end, stop) - start) for start, end in spans)
    return len(ids), supervised


def scan_chunk(task):
    i, (mode, path, start, end), stage = task
    base = stage / f"{i:06}"
    counters = Counter()
    with (
        path.open("rb") as src,
        base.with_suffix(".jsonl").open("wb") as good,
        base.with_suffix(".idx").open("wb") as index,
        base.with_suffix(".reject").open("wb") as rejected,
    ):
        src.seek(start)
        while src.tell() < end:
            offset = src.tell()
            line = src.readline()
            counters["read"] += 1
            raw = {}
            try:
                raw = json.loads(line)
                row, prompt_hash = normalize(raw, mode)
            except (KeyError, TypeError, ValueError, IndexError) as err:
                reason = str(err)
                rejected.write(
                    pack(
                        [
                            path.name,
                            offset,
                            raw.get("id", raw.get("prompt_id"))
                            if isinstance(raw, dict)
                            else None,
                            reason,
                        ]
                    )
                    + b"\n"
                )
                counters["reject:" + reason] += 1
                continue
            length, loss = measure(row)
            row.update(num_tokens=length, supervised_tokens_128k=loss)
            keep = loss >= MIN_LOSS
            if keep:
                payload = pack(row) + b"\n"
                good.write(payload)
                nbytes = len(payload)
                counters["kept"] += 1
            else:
                rejected.write(
                    pack([path.name, offset, row["id"], "below_min_loss_tokens"])
                    + b"\n"
                )
                counters["reject:below_min_loss_tokens"] += 1
                nbytes = 0
            index.write(
                pack([nbytes, length, loss, prompt_hash, digest(row["conversations"])])
                + b"\n"
            )
    return counters


def summarize(lengths):
    if not lengths:
        return {}
    q = np.quantile(lengths, [0.5, 0.95, 0.99, 1.0], method="higher").tolist()
    return dict(zip(("p50", "p95", "p99", "max"), map(int, q)))


def combine_mode(stage, dest, counters, count):
    lengths = []
    prompt_hashes, conversations = set(), set()
    supervised = above = 0
    with (
        (dest / "train.jsonl").open("wb") as data,
        (dest / "excluded.jsonl").open("wb") as excluded,
        (dest / "index.jsonl").open("wb") as index,
    ):
        for i in range(count):
            base = stage / f"{i:06}"
            for ext, out in ((".jsonl", data), (".reject", excluded)):
                with base.with_suffix(ext).open("rb") as src:
                    shutil.copyfileobj(src, out, 4 * 1024**2)
            with base.with_suffix(".idx").open("rb") as src:
                for line in src:
                    size, length, loss, prompt, conv = json.loads(line)
                    if size:
                        lengths.append(length)
                        above += length > LIMIT
                        supervised += loss
                        prompt_hashes.add(prompt)
                        conversations.add(conv)
                        index.write(line)
    assert len(lengths) == counters["kept"]
    return {
        "counters": dict(counters),
        "eligible_full_length": summarize(lengths),
        "eligible_over_128k": above,
        "supervised_tokens_128k": supervised,
        "distinct_user_histories": len(prompt_hashes),
        "distinct_conversations": len(conversations),
    }


def init_tokenizer(path):
    global TOKENIZER, IM_START, IM_END, NEWLINE, HEADER, THINK
    TOKENIZER = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    IM_START = TOKENIZER.convert_tokens_to_ids("<|im_start|>")
    IM_END = TOKENIZER.convert_tokens_to_ids("<|im_end|>")
    THINK = TOKENIZER.convert_tokens_to_ids("<think>")
    (NEWLINE,) = TOKENIZER.encode("\n", add_special_tokens=False)
    HEADER = TOKENIZER.encode("<|im_start|>assistant\n", add_special_tokens=False)


def scan(args):
    init_tokenizer(args.tokenizer)
    dest = args.output / args.mode
    if dest.exists():
        raise FileExistsError(dest)
    args.output.mkdir(parents=True, exist_ok=True)
    parts = list(chunks(args.source, args.mode))
    with tempfile.TemporaryDirectory(prefix="deepspec-parts-") as tmp:
        tasks = [(i, item, Path(tmp)) for i, item in enumerate(parts)]
        counters = Counter()
        with mp.get_context("fork").Pool(args.workers) as pool:
            for i, result in enumerate(pool.imap_unordered(scan_chunk, tasks), 1):
                counters.update(result)
                if i % 50 == 0 or i == len(tasks):
                    print(
                        f"{args.mode}: {i}/{len(tasks)} chunks, {counters['read']} rows",
                        flush=True,
                    )
        with tempfile.TemporaryDirectory(prefix=".scan-", dir=args.output) as work:
            staging = Path(work) / args.mode
            staging.mkdir()
            report = combine_mode(Path(tmp), staging, counters, len(parts))
            report.update(
                mode=args.mode, source=str(args.source), tokenizer=str(args.tokenizer)
            )
            (staging / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            staging.rename(dest)
        print(json.dumps(report), flush=True)


def mix(args):
    indices = []
    groups = {}
    reports = {}
    dest = args.output / "train.jsonl"
    if dest.exists():
        raise FileExistsError(dest)
    with contextlib.ExitStack() as stack:
        maps = []
        for i, mode in enumerate(MODES):
            directory = args.output / mode
            reports[mode] = json.loads((directory / "summary.json").read_text())
            f = stack.enter_context((directory / "train.jsonl").open("rb"))
            maps.append(
                stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
            )
            groups[mode] = set()
            offset = 0
            with (directory / "index.jsonl").open("rb") as src:
                for line in src:
                    size, _, _, prompt, _ = json.loads(line)
                    indices.append((i, offset, size))
                    groups[mode].add(prompt)
                    offset += size
            assert offset == len(maps[-1])
        random.Random(args.seed).shuffle(indices)
        work = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=args.output)))
        tmp = work / "train.jsonl"
        with tmp.open("wb", buffering=4 * 1024**2) as output:
            for i, offset, size in indices:
                output.write(maps[i][offset : offset + size])
        counts = Counter()
        token_totals = Counter()
        with tmp.open("rb", buffering=4 * 1024**2) as src:
            for line in src:
                row = json.loads(line)
                counts[row["mode"]] += 1
                token_totals[row["mode"]] += row["supervised_tokens_128k"]
        for mode in MODES:
            assert counts[mode] == reports[mode]["counters"]["kept"]
            assert token_totals[mode] == reports[mode]["supervised_tokens_128k"]
        report = {
            "seed": args.seed,
            "counts": dict(counts),
            "supervised_tokens_128k": dict(token_totals),
            "shared_user_histories": len(set.intersection(*groups.values())),
        }
        summary_path = work / "summary.json"
        summary_path.write_text(json.dumps(report, indent=2) + "\n")
        # Publish the data only after validating the entire output.
        os.link(tmp, dest)
        os.replace(summary_path, args.output / "summary.json")
    print(json.dumps(report))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--mode", choices=MODES, required=True)
    s.add_argument("--source", type=Path, required=True)
    s.add_argument("--tokenizer", type=Path, required=True)
    s.add_argument("--workers", type=int, default=24)
    m = sub.add_parser("mix")
    m.add_argument("--seed", type=int, default=42)
    for p in (s, m):
        p.add_argument("--output", type=Path, default=Path("processed_data"))
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    (scan if args.action == "scan" else mix)(args)
