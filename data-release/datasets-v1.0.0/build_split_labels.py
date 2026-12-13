"""Export the frozen HanGuard splits as a deterministic, text-free label index."""

import argparse
import csv
import gzip
import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq


SPLITS = ("train", "validation", "test")
RELEASES = (
    "three_source_remediated_20261012",
    "hanguard_two_source_remediated_20261012",
    "three_source_translation_repaired",
    "hanguard_two_source_primary_20260928",
    "three_source_wildguard122_subset_20261018",
    "three_source_fragment_clean_20261018",
)
SOURCES = {"wildguard_zh", "chinese_curated", "jailbench"}
BINARY_LABELS = {"harmful", "unharmful"}
CATEGORY_IDS = {-1, 0, 1, 2, 3, 4, 5}
LEGACY_CATEGORY_IDS = {str(value): value for value in CATEGORY_IDS}
FIELDS = (
    "dataset", "view", "split", "source",
    "prompt_harm_label", "category_id", "type_label_mask",
)


@dataclass(frozen=True)
class DatasetFile:
    dataset: str
    filename: str
    view: str = "main"
    split: str | None = None
    split_column: str | None = "split"
    source: str | None = None
    has_categories: bool = True


def input_files():
    for dataset in RELEASES:
        for split in SPLITS:
            yield DatasetFile(dataset, f"{split}.parquet", split=split)

    yield DatasetFile(
        "three_source_remediated_20261012", "benign_format_control_view.parquet",
        view="benign_format_control",
    )
    yield DatasetFile(
        "three_source_remediated_20261012", "jailbench_template_holdout_view.parquet",
        view="jailbench_template_holdout", split_column="template_view_split",
        source="jailbench", has_categories=False,
    )
    yield DatasetFile(
        "safety_perturbation_test_20261104", "dataset.parquet",
        view="combined", split="test", split_column=None,
    )


def export_rows(root, dataset):
    path = root / "data" / dataset.dataset / dataset.filename
    parquet = pq.ParquetFile(path)
    columns = ["prompt_harm_label"]
    if dataset.split_column is not None:
        columns.append(dataset.split_column)
    if dataset.source is None:
        columns.append("source")
    if dataset.has_categories:
        columns.append("category_id")
    if "type_label_mask" in parquet.schema_arrow.names:
        columns.append("type_label_mask")

    missing = set(columns) - set(parquet.schema_arrow.names)
    if missing:
        raise ValueError(f"Required metadata columns missing in {path}: {sorted(missing)}")

    row_number = 0
    for batch in parquet.iter_batches(columns=columns):
        for record in batch.to_pylist():
            split = record.get(dataset.split_column, dataset.split)
            source = record.get("source", dataset.source)
            binary_label = record["prompt_harm_label"]
            category_id = record.get("category_id")
            mask = record.get("type_label_mask")

            if isinstance(category_id, str):
                category_id = LEGACY_CATEGORY_IDS.get(category_id)
            if split not in SPLITS or (dataset.split is not None and split != dataset.split):
                raise ValueError(f"Unexpected split in {path} at row {row_number}")
            if source not in SOURCES or binary_label not in BINARY_LABELS:
                raise ValueError(f"Unexpected source or label in {path} at row {row_number}")
            if dataset.has_categories and (type(category_id) is not int or category_id not in CATEGORY_IDS):
                raise ValueError(f"Unexpected category ID in {path} at row {row_number}")
            if "type_label_mask" in columns and type(mask) is not bool:
                raise ValueError(f"Unexpected type label mask in {path} at row {row_number}")

            yield dataset.dataset, dataset.view, split, source, binary_label, category_id, mask
            row_number += 1


def write_index(root, destination):
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as compressed:
                with io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream, lineterminator="\n")
                    writer.writerow(FIELDS)
                    for dataset in input_files():
                        writer.writerows(export_rows(root, dataset))
            output.close()
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="HanGuard repository with frozen data")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("split-labels.csv.gz"))
    args = parser.parse_args()
    write_index(args.root, args.output)


if __name__ == "__main__":
    main()
