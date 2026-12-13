"""Write per-split Parquet files from the public HanGuard label index."""

import argparse
from pathlib import Path

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

from build_split_labels import BINARY_LABELS, CATEGORY_IDS, FIELDS, SOURCES, SPLITS, input_files


SCHEMA = pa.schema([
    ("source", pa.string()),
    ("prompt_harm_label", pa.string()),
    ("category_id", pa.int8()),
    ("type_label_mask", pa.bool_()),
])


def read_index(path):
    columns = {name: pa.string() for name in FIELDS}
    columns.update({field.name: field.type for field in SCHEMA})
    table = arrow_csv.read_csv(str(path), convert_options=arrow_csv.ConvertOptions(column_types=columns))
    if tuple(table.column_names) != FIELDS:
        raise ValueError(f"Unexpected label index columns in {path}")

    for name, allowed in (
        ("source", SOURCES),
        ("prompt_harm_label", BINARY_LABELS),
        ("category_id", CATEGORY_IDS | {None}),
    ):
        if set(pc.unique(table[name]).to_pylist()) - allowed:
            raise ValueError(f"Unexpected {name} values in {path}")
    return table


def partition_index(table):
    partitions = {}
    for source_file in input_files():
        directory = Path(source_file.dataset)
        if source_file.view not in {"main", "combined"}:
            directory /= source_file.view
        view_mask = pc.and_(
            pc.equal(table["dataset"], source_file.dataset),
            pc.equal(table["view"], source_file.view),
        )
        for split in (source_file.split,) if source_file.split else SPLITS:
            mask = pc.and_(view_mask, pc.equal(table["split"], split))
            rows = table.filter(mask).select(SCHEMA.names)
            if not rows.num_rows:
                raise ValueError(f"Empty partition for {directory}/{split}")
            partitions[directory / f"{split}.parquet"] = rows

    if sum(rows.num_rows for rows in partitions.values()) != table.num_rows:
        raise ValueError("Label index rows do not match the registered partitions")
    return partitions


def main():
    here = Path(__file__).parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=here / "split-labels.csv.gz")
    parser.add_argument("--output-dir", type=Path, default=here / "parquet")
    args = parser.parse_args()

    for relative_path, rows in partition_index(read_index(args.input)).items():
        path = args.output_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(rows, path, compression="zstd", compression_level=9)


if __name__ == "__main__":
    main()
