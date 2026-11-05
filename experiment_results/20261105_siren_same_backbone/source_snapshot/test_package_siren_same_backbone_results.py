"""Independent counts, frozen-label joins and incomplete-package rejection."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.hanguard import package_siren_same_backbone_results as p


def test_binary_counts_and_fixed_class_macro_are_independent():
    # TP=2, TN=1, FP=1, FN=1, deliberately asymmetric F1.
    result = p.classification_metrics([1, 1, 1, 0, 0], [1, 1, 0, 1, 0], 'binary')
    assert result['accuracy'] == pytest.approx(3/5)
    assert result['f1'] == pytest.approx(2/3)
    assert result['macro_f1'] == pytest.approx((.5+2/3)/2)
    assert result['recall'] == pytest.approx(2/3)
    assert result['precision'] == pytest.approx(2/3)
    assert result['fpr'] == .5
    assert result['confusion_matrix'] == [[1, 1], [1, 2]]
    category = p.classification_metrics([1, 2, 3], [1, 2, 2], 'category')
    assert category['accuracy'] == pytest.approx(2/3)
    # All five declared categories remain in the macro denominator.
    assert category['macro_f1'] == pytest.approx((1+2/3)/5)
    with pytest.raises(ValueError, match='Out-of-range'):
        p.classification_metrics([1, 2], [1, 0], 'category')


def test_validation_threshold_maximizes_accuracy_with_declared_tie_break():
    assert p.validation_accuracy_threshold([0, 1, 0, 1], [.1, .4, .4, .9]) == .4
    with pytest.raises(ValueError, match='Invalid validation'):
        p.validation_accuracy_threshold([0, 1], [float('nan'), .5])


@pytest.fixture
def frozen_gold(tmp_path):
    frame = pd.DataFrame(dict(base_id=list('abcdefgh'), group_id=list('ABCDEFGH'),
        source=['chinese_curated', 'wildguard_zh', 'jailbench', 'chinese_curated',
                'chinese_curated', 'chinese_curated', 'wildguard_zh', 'jailbench'],
        prompt_harm_label=['harmful', 'harmful', 'harmful', 'unharmful', 'harmful', 'harmful', 'unharmful', 'harmful'],
        category_id=[1, 2, 2, 4, 6, 5, 0, 3], type_label_mask=[True, True, True, True, True, False, False, False]))
    path = tmp_path/'labels.parquet'; frame.to_parquet(path, index=False)
    return p.gold_frame(path, p.sha(path))


def test_gold_eligibility_and_exact_identity_join_do_not_trust_copied_labels(frozen_gold):
    assert frozen_gold[frozen_gold.typed].base_id.tolist() == ['a', 'c']
    pred = frozen_gold[['base_id', 'group_id', 'source']].iloc[::-1].copy()
    aligned, y = p.align_predictions(pred, frozen_gold, 'binary')
    assert aligned.base_id.tolist() == list('abcdefgh') and y.tolist() == [1, 1, 1, 0, 1, 1, 0, 1]
    aligned, y = p.align_predictions(pred, frozen_gold, 'category', allow_all_binary_rows=True)
    assert aligned.base_id.tolist() == ['a', 'c'] and y.tolist() == [1, 2]
    with pytest.raises(ValueError, match='exact frozen'):
        p.align_predictions(pred.iloc[1:], frozen_gold, 'binary')
    with pytest.raises(ValueError, match='Duplicated'):
        p.align_predictions(pd.concat([pred, pred.iloc[:1]]), frozen_gold, 'binary')
    copied = frozen_gold[['base_id', 'group_id', 'source']].copy(); copied['gold_label'] = 0
    with pytest.raises(ValueError, match='Copied gold_label'):
        p.align_predictions(copied, frozen_gold, 'binary')


def test_probabilities_must_match_frozen_logits():
    logits = np.array([[1., 2.], [-2., 2.]])
    exp = np.exp(logits-logits.max(1, keepdims=True)); prob = exp/exp.sum(1, keepdims=True)
    frame = pd.DataFrame(dict(logit_0=logits[:, 0], logit_1=logits[:, 1],
        probability_0=prob[:, 0], probability_1=prob[:, 1]))
    np.testing.assert_array_equal(p.probabilities(frame, 'binary'), prob)
    frame.loc[0, 'probability_1'] = .9
    with pytest.raises(ValueError, match='Saved probabilities'):
        p.probabilities(frame, 'binary')


def test_aggregate_uses_three_seed_sample_std_and_rejects_partial_replicates():
    rows = [p._metric_row('SIREN', 'binary', seed,
        dict(n=100, accuracy=acc, macro_f1=acc, f1=acc, recall=acc, precision=acc, fpr=1-acc), .5)
        for seed, acc in zip([42, 43, 44], [.8, .9, 1.])]
    result = p._aggregate(rows)[0]
    assert result['accuracy_mean'] == pytest.approx(.9)
    assert result['accuracy_sample_std'] == pytest.approx(.1)
    with pytest.raises(ValueError, match='Exactly three seeds'):
        p._aggregate(rows[:2])


def test_manifest_verify_detects_tampering_and_extra_files(tmp_path):
    archive = tmp_path/'archive'; archive.mkdir()
    payload = archive/'comparison.csv'; payload.write_text('accuracy\n0.9\n')
    p.write(archive/'manifest.json', dict(clean_complete=True, perturbation_complete=False,
        files={'comparison.csv':p.sha(payload)}))
    assert p.verify_archive(archive)['clean_complete']
    extra = archive/'unexpected.txt'; extra.write_text('extra')
    with pytest.raises(ValueError, match='file set/hash'):
        p.verify_archive(archive)
    extra.unlink(); payload.write_text('accuracy\n1.0\n')
    with pytest.raises(ValueError, match='file set/hash'):
        p.verify_archive(archive)


def test_build_rejects_incomplete_clean_tests_before_creating_archive(tmp_path, monkeypatch):
    from scripts.hanguard import siren_same_backbone_study as study
    from scripts.hanguard import siren_same_backbone_training as training
    output = tmp_path/'output'; output.mkdir()
    archive = tmp_path/'no_package_yet/archive'
    monkeypatch.setattr(study, 'verify', lambda _: {})
    monkeypatch.setattr(training, 'verify_test_lock', lambda _: dict(complete=True, formal_heads=6))
    with pytest.raises(ValueError, match='All six complete'):
        p.build(output, archive)
    assert not archive.parent.exists()


def test_perturbation_completion_is_separate_and_hash_bound(tmp_path):
    output, stage = tmp_path/'output', tmp_path/'stage'; stage.mkdir()
    p.write(output/'perturbation/complete.json', dict(complete=True))
    assert p._copy_optional_perturbation(output, stage) is False
    assert not list(stage.iterdir())
    analysis = output/'perturbation/analysis'; analysis.mkdir(parents=True)
    (analysis/'metrics.csv').write_text('accuracy\n0.9\n')
    p.write(analysis/'complete.json', dict(complete=True, files={'metrics.csv':'wrong hash'}))
    with pytest.raises(ValueError, match='artifact changed'):
        p._copy_optional_perturbation(output, stage)


def test_complete_perturbation_archives_registered_plan_and_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(p, 'ROOT', tmp_path)
    output, stage = tmp_path/'output', tmp_path/'stage'; stage.mkdir()
    root = output/'perturbation'; analysis = root/'analysis'; analysis.mkdir(parents=True)
    prediction = root/'predictions.parquet'; prediction.write_bytes(b'frozen numerical predictions')
    required = ['results.json', 'metrics_per_seed.csv', 'metrics_seed_summary.csv',
                'paired_predictions.parquet', 'paired_counts.csv',
                'clean_numerical_consistency.csv', 'clean_numerical_consistency.json']
    for name in required:
        (analysis/name).write_text('{}\n')
    p.write(analysis/'results.json', dict(complete=True, predictions_sha256=p.sha(prediction)))
    sources = [tmp_path/'scripts/hanguard/siren_same_backbone_perturbation.py',
               tmp_path/'tests/test_siren_same_backbone_perturbation.py']
    for source in sources:
        source.parent.mkdir(parents=True, exist_ok=True); source.write_text('# registered source\n')
    p.write(root/'plan.json', dict(code_sha256={str(source):p.sha(source) for source in sources}))
    p.write(root/'protocol_registration.json', dict(plan_sha256=p.sha(root/'plan.json')))
    p.write(root/'complete.json', dict(complete=True, rows=7000, prediction_rows=42000,
        predictions_sha256=p.sha(prediction), plan_sha256=p.sha(root/'plan.json')))
    p.write(analysis/'complete.json', dict(complete=True, files={name:p.sha(analysis/name) for name in required}))
    assert p._copy_optional_perturbation(output, stage) is True
    assert p.sha(stage/'perturbation/protocol_registration.json') == p.sha(root/'protocol_registration.json')
    for source in sources:
        target = stage/'perturbation/source_snapshot'/str(source.relative_to(tmp_path)).replace('/', '__')
        assert p.sha(target) == p.sha(source)
    sources[0].write_text('# changed registered source\n')
    stage2 = tmp_path/'stage2'; stage2.mkdir()
    with pytest.raises(ValueError, match='Registered perturbation source changed'):
        p._copy_optional_perturbation(output, stage2)
    assert not list(stage2.iterdir())
