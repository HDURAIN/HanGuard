"""Check the public label index, or also verify local paper inputs by SHA-256."""

import argparse
import csv
import gzip
import hashlib
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
DATASET = "three_source_remediated_20261012"
SPLITS = ("train", "validation", "test")
SOURCES = {"chinese_curated", "jailbench"}
ALL_SOURCES = SOURCES | {"wildguard_zh"}
FIELDS = ["dataset", "view", "split", "source", "prompt_harm_label",
          "category_id", "type_label_mask"]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_index():
    remaining = {"README.md", "catalog.csv", "split-labels.csv.gz",
                 "build_split_labels.py", "build_split_parquet.py", "verify.py"}
    parquet = {p.relative_to(HERE).as_posix() for p in (HERE / "parquet").rglob("*.parquet")}
    if len(parquet) != 25:
        raise ValueError(f"Expected 25 label Parquet files, found {len(parquet)}")
    remaining.update(parquet)
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        expected, name = line.split()
        if name not in remaining:
            raise ValueError(f"Unexpected entry in SHA256SUMS: {name}")
        remaining.remove(name)
        if sha256(HERE / name) != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
    if remaining:
        raise ValueError(f"Incomplete SHA256SUMS: {sorted(remaining)}")

    binary, category = Counter(), Counter()
    with gzip.open(HERE / "split-labels.csv.gz", "rt", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, strict=True)
        if next(reader, None) != FIELDS:
            raise ValueError("Unexpected label header")
        for dataset, view, split, source, label, cid, mask in reader:
            if dataset != DATASET or view != "main":
                continue
            if (split not in SPLITS or source not in ALL_SOURCES
                    or cid not in {"-1", "0", "1", "2", "3", "4", "5"}
                    or label != ("unharmful" if cid == "0" else "harmful")
                    or mask != str(int(cid) > 0)):
                raise ValueError(f"Invalid main label at line {reader.line_num}")
            binary[split] += 1
            if source in SOURCES and label == "harmful" and mask == "True":
                category[split] += 1
        if reader.line_num != 442912:
            raise ValueError("Expected 442,911 label rows plus the header")

    if binary != dict(train=66802, validation=8350, test=8350) or category != dict(
            train=17440, validation=2180, test=2180):
        raise ValueError(f"Unexpected split counts: {binary}, {category}")
    print("Public label index OK (25 Parquet files, 442,911 rows, no prompt text).")
    print("split       binary  five-class")
    for split in SPLITS:
        print(f"{split:10} {binary[split]:7} {category[split]:11}")


def verify_parquet(directory):
    missing = [f"{s}.parquet" for s in SPLITS if not (directory / f"{s}.parquet").is_file()]
    if missing:
        raise ValueError(f"Missing in {directory}: {', '.join(missing)}")
    with (HERE / "catalog.csv").open(encoding="utf-8", newline="") as f:
        hashes = {row["repo_relative_path"]: row["sha256"] for row in csv.DictReader(f)}
    for split in SPLITS:
        name = f"{split}.parquet"
        actual = sha256(directory / name)
        if actual == sha256(HERE / "parquet" / DATASET / name):
            raise ValueError(f"{name} contains public labels only. Training requires the "
                             "original Parquet with prompt, base_id, group_id and split.")
        if actual != hashes[f"data/{DATASET}/{name}"]:
            raise ValueError(f"Original data SHA-256 mismatch for {directory / name}")
        print(f"{name} SHA-256 OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, help="Directory with the three original Parquet files")
    args = parser.parse_args()
    try:
        verify_index()
        if args.data_dir is not None:
            verify_parquet(args.data_dir)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Verification failed: {error}\n")
