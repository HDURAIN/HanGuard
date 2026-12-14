"""Binary labels and optional type supervision for remediated data releases.

Source binary labels remain authoritative. A missing or ambiguous type is -1;
only known harmful types 1..5 provide type supervision. Legacy releases with
known categories 0..5 may omit the explicit type mask.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONTRACT = 'hanguard_binary_type_decoupled_v1'
SPLITS = ('train', 'validation', 'test')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def label_arrays(frame, *, require_type_mask=False):
    """Validate without deriving or changing a binary label from its category."""
    required = {'category_id', 'prompt_harm_label'}
    if not required <= set(frame):
        raise ValueError(f'Missing binary/type label fields: {required - set(frame)}')
    values = pd.to_numeric(frame.category_id, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isin(values, np.arange(-1, 6)).all():
        raise ValueError('Expected integral category_id in -1..5')
    categories = values.astype(np.int64)
    if not frame.prompt_harm_label.isin(['harmful', 'unharmful']).all():
        raise ValueError('Binary labels must remain known source harmful/unharmful labels')
    harmful = frame.prompt_harm_label.eq('harmful').to_numpy()
    if ((categories > 0) & ~harmful).any() or ((categories == 0) & harmful).any():
        raise ValueError('Known category and source binary labels disagree')
    expected_mask = categories > 0
    if 'type_label_mask' not in frame:
        if require_type_mask or (categories < 0).any():
            raise ValueError('Explicit type_label_mask required for the remediated/unknown-type data')
        mask = expected_mask
    else:
        values = frame.type_label_mask.to_numpy()
        if (frame.type_label_mask.isna().any() or
                not np.isin(values, [False, True, 0, 1]).all() or
                not np.array_equal(values.astype(bool), expected_mask)):
            raise ValueError('type_label_mask must exactly identify known harmful categories 1..5')
        mask = values.astype(bool)
    return categories, mask, harmful


def release_contract(directory):
    """Require completed, hash-bound QA for an explicitly remediated release.

    """
    directory = Path(directory)
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    declared = manifest.get('dataset_contract')
    if declared is None:
        return {}
    if declared != CONTRACT:
        raise ValueError(f'Unsupported dataset_contract: {declared}')
    version = manifest.get('dataset_version')
    if not isinstance(version, str) or not version.strip():
        raise ValueError('Remediated dataset_version must be explicit')
    qa_path = directory / 'release_qa.json'
    if not qa_path.is_file():
        raise ValueError('Remediated dataset requires completed release QA before training registration')
    qa = json.loads(qa_path.read_text(encoding='utf-8'))
    if qa.get('release_status') != 'qa_complete_with_documented_limitations':
        raise ValueError('Remediated dataset release QA is not complete')
    manifest_hashes = [qa[key] for key in ('manifest_sha256', 'dataset_manifest_sha256') if key in qa]
    if not manifest_hashes or any(value != sha(manifest_path) for value in manifest_hashes):
        raise ValueError('Remediated release QA manifest hash differs')
    hashes = qa.get('split_sha256')
    if not isinstance(hashes, dict):
        raise ValueError('Remediated release QA must bind all three split hashes')
    if set(hashes) == {f'{split}.parquet' for split in SPLITS}:
        hashes = {split: hashes[f'{split}.parquet'] for split in SPLITS}
    if set(hashes) != set(SPLITS):
        raise ValueError('Remediated release QA must bind exactly the three splits')
    for split in SPLITS:
        if hashes[split] != sha(directory / f'{split}.parquet'):
            raise ValueError(f'Remediated release QA {split} hash differs')
    return dict(dataset_contract=declared, dataset_version=version)
