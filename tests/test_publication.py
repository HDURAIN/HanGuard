"""Offline checks for the reader-facing navigation and original data records."""
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit


ROOT = Path(__file__).resolve().parents[1]


def test_reader_guides_link_to_existing_files():
    # Dated experiment snapshots preserve the paths on the original server.
    guides = [
        "README.md", "archive/README.md", "data/README.md", "docs/README.md",
        "data/safety_perturbation_test_20261104/README.md",
        "docs/CHANGELOG.md", "docs/data.md", "docs/data_annotation_methodology.md",
        "docs/experiment_index.md", "docs/primary_category_standard_review.md",
        "docs/translation_repair.md", "docs/siren_same_backbone_20261105.md",
        "docs/siren_same_backbone_results_20261105.md", "experiment_results/README.md",
        "scripts/hanguard/README.md", "tests/README.md",
    ]
    for name in guides:
        guide = ROOT / name
        for href in re.findall(r"\]\(([^)]+)\)", guide.read_text(encoding="utf-8")):
            link = urlsplit(href)
            if link.scheme or link.netloc or not link.path:
                continue
            target = (guide.parent / unquote(link.path)).resolve()
            assert target.is_relative_to(ROOT) and target.exists(), (name, href)


def test_published_perturbation_metadata_matches_original_manifest():
    source = ROOT / "data/safety_perturbation_test_20261104/original"
    frozen = ROOT / "experiment_results/20261105_latest/metadata/perturbation_dataset_manifest.json"
    assert (source / "manifest.json").read_bytes() == frozen.read_bytes()
    recorded = json.loads(frozen.read_text(encoding="utf-8"))["files"]
    # The public metadata is a subset. No prompt data or review ledger is needed.
    for name in ("README.md", "coverage.json", "curated_lexicon.json",
                 "protocol.json", "verification_summary.json"):
        digest = hashlib.sha256((source / name).read_bytes()).hexdigest()
        assert digest == recorded[name]["sha256"], name
