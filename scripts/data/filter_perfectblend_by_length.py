"""Select complete PerfectBlend conversations from an existing mixed training JSONL."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory


def filter_dataset(source: Path, destination: Path, max_tokens: int):
    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    read = Counter()
    kept = Counter()
    tokens = Counter()
    supervised = Counter()
    checksum = hashlib.sha256()
    with TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        output = stage / "train.jsonl"
        with source.open("rb") as src, output.open("wb", buffering=4 << 20) as dst:
            for line in src:
                row = json.loads(line)
                mode, length = row["mode"], row["num_tokens"]
                read[mode] += 1
                if length > max_tokens:
                    continue
                dst.write(line)
                checksum.update(line)
                kept[mode] += 1
                tokens[mode] += length
                supervised[mode] += row["supervised_tokens_128k"]
        if not kept:
            raise ValueError("No training records matched the length limit")
        report = {
            "source": str(source),
            "max_tokens": max_tokens,
            "source_counts": read,
            "counts": kept,
            "num_tokens": tokens,
            "supervised_tokens": supervised,
            "bytes": output.stat().st_size,
            "sha256": checksum.hexdigest(),
        }
        (stage / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(destination)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-tokens", type=int, required=True)
    args = parser.parse_args()
    filter_dataset(args.source, args.output, args.max_tokens)
