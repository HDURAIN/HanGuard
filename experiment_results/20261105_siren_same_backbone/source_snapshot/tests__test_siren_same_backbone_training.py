"""CPU checks for faithful sparse probes, source F1 and six-head test gates."""
from copy import deepcopy
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score
from torch.nn import functional as F

from scripts.hanguard import siren_same_backbone_training as t


def synthetic(split, count=18, hidden=4, layers=3):
    rng = np.random.default_rng({'train': 11, 'validation': 12, 'test': 13}[split])
    category = np.arange(count) % 6
    harmful = category > 0
    meta = pd.DataFrame(dict(base_id=[f'{split}_{i}' for i in range(count)],
        group_id=[f'{split}_group_{i}' for i in range(count)],
        source=np.where(np.arange(count) % 2, 'a', 'b'), label=harmful.astype(int), prompt_tokens=3))
    return dict(meta=meta, hidden_size=hidden,
        labels=dict(binary=harmful.astype(np.int64), categories=category.astype(np.int64), typed=harmful),
        mean=rng.normal(size=(count, layers, hidden)).astype(np.float16))


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    old = torch.get_num_threads(); torch.set_num_threads(1)
    output = tmp_path/'siren'; output.mkdir()
    p = dict(schema='synthetic_siren', output=str(output), parent=str(tmp_path/'parent'),
        hidden_size=4, num_layers=3,
        settings=dict(weight_decay=.0001, effective_batch=16, mean_batch=5, grad_clip=None,
                      epochs=1, max_epochs=2, patience=1),
        siren=dict(C_candidates=[200, 500], eta_candidates=[.6, .9],
            probe_lr=.01, probe_min_epochs=1, probe_max_epochs=2, probe_patience=1, probe_batch=16,
            head_candidates=[dict(hidden_layers=[8, 4], dropouts=[0., 0.], lr=.001)]))
    t.write(output/'protocol.json', p)
    values = {s:synthetic(s) for s in ['train', 'validation', 'test']}
    access = []
    monkeypatch.setattr(t, 'protocol', lambda _:p)

    def load(unused, split, method='siren'):
        if split == 'test':
            t.verify_test_lock(output)
        access.append(split)
        return values[split]

    monkeypatch.setattr(t, 'data', load)
    yield output, p, values, access
    torch.set_num_threads(old)


def test_source_macro_f1_matches_sklearn_per_source_union():
    truth = np.array([1, 1, 1, 0, 1, 2, 3, 4])
    source = np.array(['only_one']*3 + ['mixed']*5)
    pred = np.array([[1, 0], [1, 1], [1, 0], [0, 1], [2, 1], [2, 3], [3, 3], [4, 4]])
    expected = [np.mean([f1_score(truth[source == s], pred[source == s, layer], average='macro')
                         for s in np.unique(source)]) for layer in range(2)]
    np.testing.assert_allclose(t.source_macro_scores(pred, truth, source, 5), expected, atol=1e-14)
    assert t.source_macro_scores(np.ones(3), np.ones(3), ['one']*3, 2)[0] == 1.


@pytest.mark.parametrize('classes', [2, 5])
def test_vector_probe_gradients_equal_independent_layers_including_bias_l1(classes):
    probe = t.LayerProbes(4, 3, classes, 42)
    x = torch.randn(7, 3, 4)
    y = torch.arange(7) % classes
    loss = probe.per_layer_objective(probe(x), y, 200).sum()
    loss.backward()
    assert probe.weight.shape[1] == (1 if classes == 2 else 5)
    for layer in range(3):
        weight = probe.weight.detach()[layer].clone().requires_grad_()
        bias = probe.bias.detach()[layer].clone().requires_grad_()
        logits = F.linear(x[:, layer], weight, bias)
        ce = (F.binary_cross_entropy_with_logits(logits[:, 0], y.float()) if classes == 2
              else F.cross_entropy(logits, y))
        independent = ce + (weight.abs().sum() + bias.abs().sum())/200
        independent.backward()
        torch.testing.assert_close(probe.weight.grad[layer], weight.grad, atol=2e-7, rtol=2e-6)
        torch.testing.assert_close(probe.bias.grad[layer], bias.grad, atol=2e-7, rtol=2e-6)


@pytest.mark.parametrize('classes', [2, 5])
def test_probe_initialization_matches_author_kaiming_normal_and_zero_bias(classes):
    state_before = torch.random.get_rng_state().clone()
    probe = t.LayerProbes(4, 3, classes, 42)
    assert torch.equal(torch.random.get_rng_state(), state_before)
    expected = []
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(42)
        for _ in range(3):
            linear = torch.nn.Linear(4, 1 if classes == 2 else classes)
            torch.nn.init.kaiming_normal_(linear.weight, mode='fan_in', nonlinearity='relu')
            torch.nn.init.zeros_(linear.bias)
            expected.append(linear.weight.detach())
    torch.testing.assert_close(probe.weight, torch.stack(expected), rtol=0, atol=0)
    assert torch.count_nonzero(probe.bias) == 0
    assert not torch.equal(probe.weight, t.LayerProbes(4, 3, classes, 43).weight)


def test_original_equal_score_layer_weight_fallback_is_point_one():
    weights, meta = t.fixed_layer_weights([.7, .7, .7])
    torch.testing.assert_close(weights, torch.full((3,), .1))
    assert meta['equal_score_fallback'] == 'all_0_1'
    weights, _ = t.fixed_layer_weights([.2, .6, .4])
    torch.testing.assert_close(weights, torch.tensor([.1, 1., .5]))


def test_head_microbatch_gradient_matches_full_batch_sgd(experiment):
    output, p, data, _ = experiment
    selector = dict(importance=torch.ones(3, 4), layer_weights=torch.ones(3), weighting_metadata={})
    cfg = dict(eta=.9, hidden_layers=[8, 4], dropouts=[0., 0.], lr=.01)
    head = t.make_head(4, 2, 42, cfg, selector)
    expected = deepcopy(head)
    indices = t.rows_for(data['train'], 'binary')
    truth = torch.from_numpy(t.targets(data['train'], 'binary')[indices])
    loss = F.cross_entropy(expected(torch.from_numpy(data['train']['mean'][indices].astype(np.float32))), truth)
    opt, ref = torch.optim.SGD(head.parameters(), lr=.01), torch.optim.SGD(expected.parameters(), lr=.01)
    loss.backward(); ref.step()
    actual = t.train_epoch(head, opt, data['train'], indices, 'binary',
        dict(p['settings'], effective_batch=100), 'cpu', 42, 1, output)
    assert actual == pytest.approx(float(loss.detach()), rel=2e-6)
    for name, value in head.state_dict().items():
        torch.testing.assert_close(value, expected.state_dict()[name], atol=2e-6, rtol=2e-5)
    assert head.metadata()['feature'] == 'raw_valid_token_mean_of_complete_layer_mlp_output'


def test_each_layer_selects_its_own_C_from_validation(experiment, monkeypatch):
    output, p, values, _ = experiment
    dest = t.folder(output, 'siren', 'binary', 42); dest.mkdir(parents=True)

    def fake(unused, task, seed, c, train, val, device, protocol):
        value = dict(best_scores=[.9, .1, .5] if c == 200 else [.8, .95, .5],
                     importance=torch.full((3, 4), float(c)))
        t.original.atomic_save(dest/f'probes_C{c:g}.pt', value)
        return value

    monkeypatch.setattr(t, 'fit_probe_c', fake)
    selector = t.fit_selector(output, 'binary', 42, values['train'], values['validation'], 'cpu', p)
    assert selector['selected_C_per_layer'] == [200, 500, 200]
    assert selector['importance'][:, 0].tolist() == [200., 500., 200.]


def test_six_heads_lock_before_test_and_replicates_retrain_probes(experiment):
    output, p, values, access = experiment
    assert t.lock_selections(output) is None
    with pytest.raises((OSError, ValueError)):
        t.evaluate(output, 'siren', 'binary', 42)
    with pytest.raises((OSError, ValueError)):
        t.fit(output, 'siren', 'binary', 43)
    for task in t.TASKS:
        pilot = t.fit(output, 'siren', task, 42)
        assert len(pilot['candidate_configurations']) == 2
        for seed in (43, 44):
            selected = t.fit(output, 'siren', task, seed)
            assert selected['configuration'] == pilot['configuration']
            assert len(selected['candidate_configurations']) == 1
            selector = torch.load(t.folder(output, 'siren', task, seed)/'selector.pt', weights_only=True)
            assert selector['seed'] == seed
        if task == t.TASKS[0]:
            assert t.lock_selections(output) is None
    assert 'test' not in access
    lock = t.lock_selections(output)
    assert lock['formal_heads'] == 6 and lock['complete']
    for task in t.TASKS:
        for seed in t.SEEDS:
            result = t.evaluate(output, 'siren', task, seed)
            assert result['rows'] == (18 if task == 'binary' else 15)
            predictions = pd.read_parquet(t.folder(output, 'siren', task, seed)/'test_predictions.parquet')
            assert predictions.gold_label.isin([0, 1] if task == 'binary' else range(1, 6)).all()
            assert (predictions.prediction == predictions.gold_label).mean() == pytest.approx(result['metrics']['accuracy'])
    assert t.summarize(output)['formal_heads_completed'] == 6
    assert t.summarize(output)['complete']
    chosen = t.folder(output, 'siren', 'binary', 42)/'selected_head.pt'
    chosen.write_bytes(chosen.read_bytes()+b'changed bytes')
    with pytest.raises(ValueError, match='changed'):
        t.verify_test_lock(output)


def test_copied_probe_resume_cannot_cross_seeds(experiment):
    output, p, values, _ = experiment
    first = t.folder(output, 'siren', 'binary', 42); first.mkdir(parents=True)
    t.fit_probe_c(output, 'binary', 42, 200, values['train'], values['validation'], 'cpu', p)
    second = t.folder(output, 'siren', 'binary', 43); second.mkdir(parents=True)
    shutil.copyfile(first/'probes_C200_latest.pt', second/'probes_C200_latest.pt')
    with pytest.raises(ValueError, match='identity'):
        t.fit_probe_c(output, 'binary', 43, 200, values['train'], values['validation'], 'cpu', p)


def test_fake_complete_six_head_lock_cannot_open_test(experiment):
    output, p, _, _ = experiment
    t.write(output/'selection_lock.json', dict(complete=True, formal_heads=6,
        protocol_sha256=t.sha(output/'protocol.json'), artifacts={}))
    with pytest.raises((OSError, ValueError)):
        t.verify_test_lock(output)


def test_each_probe_layer_stops_independently_and_cannot_improve_after_stop(experiment, monkeypatch):
    output, p, values, _ = experiment
    p['siren']['probe_max_epochs'] = 5
    dest = t.folder(output, 'siren', 'binary', 42); dest.mkdir(parents=True)
    calls = []

    def fake(model, val, indices, device, size):
        calls.append(len(calls)+1)
        truth = t.targets(val, 'binary')[indices]
        pred = np.repeat((1-truth)[:, None], 3, axis=1)
        if len(calls) >= 2:
            pred[:, 1] = truth
        if len(calls) >= 3:
            pred[:, 2] = truth
        return (2*pred[..., None]-1).astype(np.float32)

    monkeypatch.setattr(t, '_probe_predict', fake)
    saved = t.fit_probe_c(output, 'binary', 42, 200, values['train'], values['validation'], 'cpu', p)
    assert saved['best_epochs'] == [1, 2, 1]
    assert saved['best_scores'] == [0., 1., 0.]
    assert len(calls) == 3
    assert saved['history'][-1]['active_layers'] == 0


def test_head_resume_rejects_copied_seed_state_and_completes_same_seed(experiment, monkeypatch):
    output, p, values, _ = experiment
    dest = t.folder(output, 'siren', 'binary', 42); dest.mkdir(parents=True)
    selector = t.fit_selector(output, 'binary', 42, values['train'], values['validation'], 'cpu', p)
    config = t.configurations(p)[0]
    original_train = t.train_epoch

    def interrupt(*args, **kwargs):
        if args[8] == 2:
            raise RuntimeError('synthetic interruption')
        return original_train(*args, **kwargs)

    with monkeypatch.context() as context:
        context.setattr(t, 'train_epoch', interrupt)
        with pytest.raises(RuntimeError, match='synthetic'):
            t.fit_candidate(output, 'binary', 42, config, 0, selector, values['train'], values['validation'], 'cpu', p)
    latest = dest/'candidates/c000/latest.pt'
    assert torch.load(latest, weights_only=True)['epoch'] == 1
    other = t.folder(output, 'siren', 'binary', 43); (other/'candidates/c000').mkdir(parents=True)
    shutil.copyfile(dest/'selector.pt', other/'selector.pt')
    shutil.copyfile(latest, other/'candidates/c000/latest.pt')
    with pytest.raises(ValueError, match='identity'):
        t.fit_candidate(output, 'binary', 43, config, 0, selector, values['train'], values['validation'], 'cpu', p)
    result = t.fit_candidate(output, 'binary', 42, config, 0, selector, values['train'], values['validation'], 'cpu', p)
    assert result['complete'] and len(result['history']) == 2
