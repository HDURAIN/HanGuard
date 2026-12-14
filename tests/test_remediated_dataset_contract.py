"""Prevent type uncertainty from silently altering binary targets or releases."""
import json

import numpy as np
import pandas as pd
import pytest

from scripts.hanguard import remediated_dataset_contract as contract


def dump(path, data):
    path.write_text(json.dumps(data), encoding='utf-8')


def frame(split='train'):
    return pd.DataFrame(dict(
        base_id=[f'{split}-{i}' for i in range(4)],
        group_id=[f'{split}-group-{i}' for i in range(4)],
        split=[split] * 4, source=['wildguard_zh'] * 4,
        prompt=[f'{split} 完整样本 {i}' for i in range(4)],
        prompt_tokens=[2] * 4, category_id=[0, 2, -1, -1],
        type_label_mask=[False, True, False, False],
        prompt_harm_label=['unharmful', 'harmful', 'harmful', 'unharmful']))


def write_qa(directory):
    dump(directory / 'release_qa.json', dict(
        release_status='qa_complete_with_documented_limitations',
        manifest_sha256=contract.sha(directory / 'manifest.json'),
        split_sha256={split: contract.sha(directory / f'{split}.parquet') for split in contract.SPLITS}))


@pytest.fixture
def release(tmp_path):
    for split in contract.SPLITS:
        frame(split).to_parquet(tmp_path / f'{split}.parquet', index=False)
    dump(tmp_path / 'manifest.json', dict(dataset_contract=contract.CONTRACT,
        dataset_version='three_source_remediated_20261012'))
    write_qa(tmp_path)
    return tmp_path


def test_unknown_type_preserves_both_source_binary_labels_without_type_targets():
    data = frame()
    before = data.copy(deep=True)
    categories, mask, binary = contract.label_arrays(data, require_type_mask=True)
    np.testing.assert_array_equal(categories, [0, 2, -1, -1])
    np.testing.assert_array_equal(mask, [False, True, False, False])
    np.testing.assert_array_equal(binary, [False, True, True, False])
    pd.testing.assert_frame_equal(data, before)


@pytest.mark.parametrize('index,category', [(0, 1), (1, 0)])
def test_known_type_cannot_contradict_source_binary(index, category):
    data = frame(); data.loc[index, 'category_id'] = category
    data['type_label_mask'] = data.category_id.gt(0)
    with pytest.raises(ValueError, match='binary labels disagree'):
        contract.label_arrays(data)


@pytest.mark.parametrize('problem', ['missing', 'safe_true', 'unknown_true', 'harmful_false', 'null', 'string'])
def test_missing_or_wrong_type_mask_is_rejected(problem):
    data = frame()
    if problem == 'missing': data = data.drop(columns='type_label_mask')
    else:
        index, value = dict(safe_true=(0, True), unknown_true=(2, True),
            harmful_false=(1, False), null=(3, None), string=(1, 'True'))[problem]
        data['type_label_mask'] = data.type_label_mask.astype(object)
        data.loc[index, 'type_label_mask'] = value
    with pytest.raises(ValueError, match='type_label_mask'):
        contract.label_arrays(data)


def test_legacy_known_categories_may_omit_mask_but_new_contract_may_not():
    data = frame().iloc[:2].drop(columns='type_label_mask')
    _, mask, _ = contract.label_arrays(data)
    np.testing.assert_array_equal(mask, [False, True])
    with pytest.raises(ValueError, match='Explicit type_label_mask'):
        contract.label_arrays(data, require_type_mask=True)


def test_release_binds_all_three_splits(release):
    assert contract.release_contract(release) == {
        'dataset_contract': contract.CONTRACT,
        'dataset_version': 'three_source_remediated_20261012',
    }


@pytest.mark.parametrize('problem', ['missing_qa', 'pending_qa', 'manifest_drift', 'data_drift', 'missing_split_hash'])
def test_unaccepted_or_changed_release_cannot_register(release, problem):
    path = release / 'release_qa.json'
    if problem == 'missing_qa': path.unlink()
    elif problem == 'manifest_drift':
        manifest = json.loads((release / 'manifest.json').read_text())
        manifest['dataset_version'] = 'changed'
        dump(release / 'manifest.json', manifest)
    elif problem == 'data_drift':
        data = pd.read_parquet(release / 'train.parquet'); data.loc[0, 'prompt'] += ' 改动'
        data.to_parquet(release / 'train.parquet', index=False)
    else:
        qa = json.loads(path.read_text())
        if problem == 'pending_qa': qa['release_status'] = 'candidate_pending_root_qa'
        else: del qa['split_sha256']['test']
        dump(path, qa)
    with pytest.raises(ValueError, match='QA'):
        contract.release_contract(release)
