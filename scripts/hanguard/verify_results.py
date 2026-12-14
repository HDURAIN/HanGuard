"""Verify the published result files against their bundled SHA-256 manifests.

Only the archives and their listed documents are needed. This does not verify
the original machine's inputs, weights, or the accuracy of the experiments.
"""
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
BUNDLES = (
    "20261022_clean_ablation",
    "20261025_paper_ready",
    "20261025_qwen3guard_clean_test_v2",
    "20261025_paper_followups",
    "20261026_siren_native",
    "20261105_latest",
    "20261105_siren_same_backbone",
)


def unique_fields(pairs):
    fields = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"Duplicate manifest entry: {key}")
        fields[key] = value
    return fields


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_fields)
    files = manifest["files"]
    if isinstance(files, list):  # The main study lists source and output hashes separately.
        files = unique_fields((item["path"], item["sha256"]) for item in files)
    docs = manifest.get("documents", {})
    if not isinstance(files, dict) or not files or not isinstance(docs, dict):
        raise ValueError("Invalid manifest")
    return files, docs


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_bundle(root, name):
    folder = root / "experiment_results" / name
    files, docs = read_manifest(folder / "manifest.json")
    expected = set(files) | {"manifest.json"}
    if name == "20261025_paper_followups":
        # The packager excludes all manifests, including the MacBERT submanifest.
        nested, _ = read_manifest(folder / "external/manifest.json")
        expected.add("external/manifest.json")
        if {"external/" + key: value for key, value in nested.items()} != {
            key: value for key, value in files.items() if key.startswith("external/")
        }:
            raise ValueError("Inconsistent external/manifest.json")

    missing, mismatched = [], []
    for base, entries in ((folder, files), (root, docs)):
        for key, digest in entries.items():
            path = base / key
            scope = folder if base == folder else root / "docs"
            if scope not in path.resolve().parents or path.relative_to(base).as_posix() != key:
                raise ValueError(f"Invalid manifest path: {key}")
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError(f"Invalid SHA-256: {key}")
            if not path.is_file():
                missing.append(key)
            elif sha256(path) != digest:
                mismatched.append(key)
    actual = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}
    unlisted = sorted(actual - expected)
    return dict(valid=not (missing or mismatched or unlisted), files=len(files), documents=len(docs),
                missing=missing, mismatched=mismatched, unlisted=unlisted)


def verify(root=ROOT):
    bundles = {}
    for name in BUNDLES:
        try:
            bundles[name] = verify_bundle(root.resolve(), name)
        except (OSError, ValueError, TypeError, KeyError) as error:
            bundles[name] = dict(valid=False, error=str(error))
    return dict(valid=all(b["valid"] for b in bundles.values()),
                files=sum(b.get("files", 0) for b in bundles.values()),
                documents=sum(b.get("documents", 0) for b in bundles.values()), bundles=bundles)


if __name__ == "__main__":
    report = verify()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    raise SystemExit(0 if report["valid"] else 1)
