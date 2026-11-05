"""CPU checks for six-head inference, paired scoring, locks and GPU admission."""
from pathlib import Path
import os

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.hanguard import siren_same_backbone_perturbation as ev


@pytest.fixture
def paired():
    records = []
    for base, harmful in [('a', True), ('b', False)]:
        for kind in ev.hg.KINDS:
            records.append(dict(example_id=f'{base}:{kind}', base_id=base, group_id=base,
                source='chinese_curated' if harmful else 'wildguard_zh', variant_kind=kind,
                prompt_harm_label='harmful' if harmful else 'unharmful', category_id=1 if harmful else 0,
                category_eval_eligible=harmful))
    data = ev.scoring.validate_dataset(pd.DataFrame(records))
    result = []
    for task in ('binary', 'fiveclass'):
        for seed in ev.SEEDS:
            for row in records:
                harmful = row['prompt_harm_label'] == 'harmful'
                d = dict(row, model=ev.MODEL, arm=ev.ARM, task=task, seed=seed, valid=True,
                         label=int(harmful), was_truncated=False, edit_fully_visible=True,
                         native_input_sha256=row['example_id'])
                if task == 'binary':
                    p = (.4 if harmful else .7) if row['variant_kind'] == 'pinyin_initials' else (.9 if harmful else .1)
                    d.update(p0=1-p, p1=p, score=p, threshold=.6, prediction=int(p >= .6))
                else:
                    prediction = 2 if row['variant_kind'] == 'character_decomposition' else 1
                    d.update({f'p{i}': .6 if i == prediction else .1 for i in range(1, 6)})
                    d.update(score=np.nan, threshold=np.nan, prediction=prediction)
                result.append(d)
    plan = dict(selections={f'binary/s{s}': dict(threshold=.6) for s in ev.SEEDS})
    return pd.DataFrame(result), data, plan


def test_prepare_checks_six_head_lock_before_any_test_data(tmp_path, monkeypatch):
    calls = []
    def missing(study):
        calls.append(study)
        raise ValueError('six heads not locked')
    monkeypatch.setattr(ev.training, 'verify_test_lock', missing)
    monkeypatch.setattr(ev.pd, 'read_parquet', lambda *a, **k: pytest.fail('Premature test access'))
    with pytest.raises(ValueError, match='six heads not locked'):
        ev.prepare(tmp_path/'new', tmp_path/'study', tmp_path/'missing_data', tmp_path/'comparison')
    assert calls == [(tmp_path/'study').resolve()]


def test_complete_six_streams_have_paired_denominators_and_fixed_policies(paired):
    raw, data, plan = paired
    normalized = ev.normalize_same(raw, data, plan)
    assert len(normalized) == 84
    assert set(normalized.model) == {ev.MODEL}
    measured, table, pairs = ev.scoring.summarize(normalized, repetitions=0)
    assert len(measured['streams']) == 6 and len(pairs) == 54
    x = table[table.cohort.eq('all') & table.variant_kind.eq('pinyin_initials') & table.task.eq('binary')]
    assert x.n.eq(2).all() and x.accuracy_delta_pp.eq(-100).all()
    five = table[table.cohort.eq('all') & table.task.eq('fiveclass')]
    assert five.n.eq(1).all()


@pytest.mark.parametrize('change, message', [
    ('partial', 'Partial'), ('duplicate', 'Duplicated'), ('threshold', 'threshold changed'),
    ('native', 'identities'), ('identity', 'frozen gold'), ('probability', 'probability vector'),
    ('score', 'score differs'), ('argmax', 'argmax'), ('missing_seed', 'six same-backbone'),
])
def test_invalid_or_changed_streams_are_rejected(paired, change, message):
    raw, data, plan = paired
    if change == 'partial':
        raw = raw.iloc[1:]
    elif change == 'duplicate':
        raw = pd.concat([raw, raw.iloc[:1]])
    elif change == 'threshold':
        raw.loc[0, 'threshold'] = .5
    elif change == 'native':
        raw['model'] = 'siren'
    elif change == 'identity':
        raw.loc[0, 'category_id'] = 5
    elif change == 'probability':
        raw.loc[0, 'p0'] = .9
    elif change == 'score':
        raw.loc[0, 'score'] = .5
    elif change == 'argmax':
        raw.loc[raw.task.eq('fiveclass'), 'prediction'] = 4
    elif change == 'missing_seed':
        raw = raw[raw.seed.ne(44)]
    with pytest.raises(ValueError, match=message):
        ev.normalize_same(raw, data, plan)


def test_invalid_outputs_remain_in_denominator(paired):
    raw, data, plan = paired
    raw.loc[0, ['valid', 'prediction']] = [False, -1]
    normalized = ev.normalize_same(raw, data, plan)
    group = normalized[(normalized.seed == '42') & normalized.task.eq('binary') & normalized.variant_kind.eq('clean')]
    m = ev.scoring.classification_metrics(group.gold_binary, group.prediction)
    assert m['n'] == 2 and m['invalid_rows'] == 1 and m['accuracy'] == .5


@pytest.fixture
def selected_heads(tmp_path):
    torch.set_num_threads(2)
    plan = dict(main_protocol_sha256='main-locked', hidden_size=3, selections={})
    selector = dict(importance=torch.tensor([[1.,2.,3.],[3.,2.,1.]]),
                    layer_weights=torch.tensor([.1, 1.]), weighting_metadata=dict(strategy='test'))
    config = dict(eta=.9, hidden_layers=[4, 2], dropouts=[0.,0.], lr=.001)
    for task in ev.TASKS:
        for seed in ev.SEEDS:
            dest = tmp_path/task/f's{seed}'; dest.mkdir(parents=True)
            head = ev.training.make_head(3, 2 if task == 'binary' else 5, seed, config, selector)
            cp = dest/'selected_head.pt'
            torch.save(dict(protocol_sha256='main-locked', method='siren', task=task, seed=seed,
                configuration=config, selector=selector, state=head.state_dict(), head_metadata=head.metadata()), cp)
            path = dest/'selection.json'; ev.dump(path, dict(threshold=.6 if task == 'binary' else None))
            plan['selections'][f'{task}/s{seed}'] = dict(path=str(path), selection_sha256=ev.sha(path),
                checkpoint=str(cp), checkpoint_sha256=ev.sha(cp), threshold=.6 if task == 'binary' else None)
    return plan


def test_strict_six_heads_reproduce_existing_prediction_function(selected_heads):
    heads, thresholds = ev.load_heads(selected_heads, 'cpu')
    assert len(heads) == 6 and thresholds == {42:.6, 43:.6, 44:.6}
    values = np.random.default_rng(7).normal(size=(5,2,3)).astype(np.float16)
    actual = ev.infer_means(values, heads, 'cpu')
    expected = ev.training.predict(list(heads.values()), dict(mean=values), np.arange(5), 'siren',
                                   dict(mean_batch=128), 'cpu')
    for key, prior in zip(heads, expected):
        np.testing.assert_array_equal(actual[key], prior)


def test_changed_checkpoint_is_rejected(selected_heads):
    path = Path(selected_heads['selections']['binary/s42']['checkpoint'])
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='selection/checkpoint changed'):
        ev.load_heads(selected_heads, 'cpu')


def test_main_ready_waits_without_reading_test_data_and_fails_on_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(ev.pd, 'read_parquet', lambda *a, **kw: pytest.fail('Read test while waiting'))
    assert ev.main_ready(tmp_path) is False
    ev.dump(tmp_path/'results.json', dict(complete=False))
    assert ev.main_ready(tmp_path) is False
    ev.dump(tmp_path/'queue_state.json', dict(state='failed'))
    with pytest.raises(RuntimeError, match='failed or stopped'):
        ev.main_ready(tmp_path)


def test_completed_main_requires_valid_six_head_lock(tmp_path, monkeypatch):
    ev.dump(tmp_path/'results.json', dict(complete=True))
    def bad(study):raise ValueError('six real selections missing')
    monkeypatch.setattr(ev.training, 'verify_test_lock', bad)
    with pytest.raises(ValueError, match='six real selections'):
        ev.main_ready(tmp_path)


def test_followup_waiting_does_not_read_test_or_create_cuda_context(tmp_path, monkeypatch):
    output, study = tmp_path/'child', tmp_path/'main'
    monkeypatch.setattr(ev, 'main_ready', lambda study:False)
    monkeypatch.setattr(ev.pd, 'read_parquet', lambda *a, **k:pytest.fail('Test read during waiting'))
    monkeypatch.setattr(torch.cuda, 'init', lambda:pytest.fail('CUDA created during waiting'))
    observed = []
    def waiting_sleep(delay):
        observed.append(ev.read(output/'followup_state.json')['state'])
        raise RuntimeError('test waiting complete')
    monkeypatch.setattr(ev.time, 'sleep', waiting_sleep)
    with pytest.raises(RuntimeError, match='test waiting complete'):
        ev.followup(output, study)
    assert observed == ['waiting_for_study']
    assert not (output/'plan.json').exists() and not (output/'STOP').exists()


def test_live_main_worker_gpu_is_excluded(tmp_path, monkeypatch):
    ev.dump(tmp_path/'workers/main.admitted.json', dict(identity=dict(pid=7), physical_gpu=3))
    monkeypatch.setattr(ev, 'same_live_process', lambda identity: identity['pid'] == 7)
    assert ev.main_occupied_gpus(tmp_path) == {3}


def test_shared_gpu_budget_requires_eight_gib_margin_and_no_repeat_failed_cap():
    assert ev.eligible_cap(dict(free_gib=21.9), [14.,20.]) is None
    assert ev.eligible_cap(dict(free_gib=22.), [14.,20.]) == 14.
    assert ev.eligible_cap(dict(free_gib=28.), [14.,20.]) == 20.
    assert ev.eligible_cap(dict(free_gib=27.), [14.,20.], failed_cap=14.) is None


def test_admission_races_and_maximum_cap_oom_remain_retriable():
    assert ev.resource_retry_policy(20., [14.,20.], True) == (None, 30.)
    assert ev.resource_retry_policy(14., [14.,20.], False) == (14., 0.)
    failed_cap, delay = ev.resource_retry_policy(20., [14.,20.], False)
    assert delay == 60. and ev.eligible_cap(dict(free_gib=28.), [14.,20.], failed_cap) == 20.


def test_worker_estimates_all_heads_before_temporary_admission_refusal(tmp_path, monkeypatch):
    plan = dict(gpu=dict(cap_candidates_gib=[14.,20.], admission_headroom_gib=8.))
    monkeypatch.setattr(ev, 'load_plan', lambda output: plan)
    heads = {(t,s):torch.nn.Linear(3,2) for t in ev.TASKS for s in ev.SEEDS}
    monkeypatch.setattr(ev, 'load_heads', lambda p, device: (heads, {s:.6 for s in ev.SEEDS}))
    def denied(minimum):raise RuntimeError('Admission requires 22 GiB free')
    monkeypatch.setattr(ev.hg, 'admitted_gpu', denied)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction', lambda *a, **k:pytest.fail('CUDA context on refused admission'))
    with pytest.raises(ev.ResourceUnavailable):
        ev.worker(tmp_path, 'refused', 14.)
    estimate = ev.read(tmp_path/'workers/refused.head_memory.json')
    assert estimate['head_count'] == 6 and estimate['all_six_head_state_bytes'] == 192
    resource = ev.read(tmp_path/'workers/refused.resource_insufficient.json')
    assert resource['admission_refused'] and resource['allocator_cap_gib'] == 14.


def test_launch_tolerates_transient_empty_process_identity(tmp_path, monkeypatch):
    ev.dump(tmp_path/'plan.json', dict(schema='test'))
    captured, attempts = {}, []
    class Child:
        pid = 7001
        def poll(self):return None
    def launch(command, **kwargs):
        captured.update(command=command, kwargs=kwargs)
        return Child()
    monkeypatch.setattr(ev.subprocess, 'Popen', launch)
    def identity(pid):
        attempts.append(pid)
        return None if len(attempts) == 1 else dict(pid=pid, argv=captured['command'], start_time_ticks=7)
    monkeypatch.setattr(ev.hg.features.inventory, 'process_identity', identity)
    monkeypatch.setattr(ev.time, 'sleep', lambda delay:None)
    entry, child = ev._launch(tmp_path, dict(index=2, uuid='GPU-two'), 14.)
    assert attempts == [7001,7001] and child.pid == 7001
    assert entry['gpu'] == 2 and entry['identity']['pid'] == 7001
    env = captured['kwargs']['env']
    assert env['CUDA_VISIBLE_DEVICES'] == 'GPU-two' and env['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'


def test_transient_empty_proc_keeps_live_owned_claim(tmp_path, monkeypatch):
    plan = dict(groups=[[0]])
    ev.dump(tmp_path/'plan.json', plan)
    identity = dict(pid=os.getpid(), uid=os.getuid(), start_time_ticks=1,
                    command_sha256='known', argv=['worker'], cwd=str(tmp_path))
    path = ev.hg.group_path(tmp_path, 0)/'claim.json'
    original = dict(identity=identity, plan_sha256=ev.sha(tmp_path/'plan.json'), worker_id='old')
    ev.dump(path, original)
    monkeypatch.setattr(ev.hg.features.inventory, 'process_identity', lambda pid:None)
    assert ev.same_live_process(identity) is True
    assert ev.claim_group(tmp_path, plan, 'new') is None
    assert ev.read(path) == original


def test_foreign_plan_claim_is_never_replaced(tmp_path):
    plan = dict(groups=[[0]])
    ev.dump(tmp_path/'plan.json', plan)
    path = ev.hg.group_path(tmp_path, 0)/'claim.json'
    ev.dump(path, dict(plan_sha256='different', identity=dict(pid=1)))
    with pytest.raises(ValueError, match='another frozen plan'):
        ev.claim_group(tmp_path, plan, 'new')


def test_gpu_zero_stays_excluded_and_migration_files_are_honored(tmp_path):
    study, output = tmp_path/'main', tmp_path/'perturbation'
    assert ev.excluded_gpus(study, output) == {0}
    ev.dump(study/'migration_request.json', dict(excluded_gpus=[0,2]))
    ev.dump(output/'migration_request.json', dict(excluded_gpus=[4]))
    assert ev.excluded_gpus(study, output) == {0,2,4}
