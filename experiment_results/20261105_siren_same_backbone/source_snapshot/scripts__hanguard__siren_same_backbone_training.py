"""Validation-selected SIREN on the parent's frozen Qwen3.5 backbone.

This is a method adaptation, not the author-released SIREN checkpoint.
Binary probes follow the author's scalar BCE formulation. The five-class
extension uses softmax probes and shift-invariant coefficient importance.
Only six final heads exist, and all six must be locked before test access.
"""
from __future__ import annotations

import copy
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from scripts.hanguard import clean_ablation_training as original
from scripts.hanguard import paper_pooling_controls as pooling
from scripts.hanguard.basic_comparison_siren import SirenHead, select_neurons
from scripts.hanguard.basic_comparison_training import rows_for, targets, predict

METHODS, TASKS, SEEDS = ('siren',), ('binary', 'category'), (42, 43, 44)
read, write, sha = pooling.read, pooling.write, pooling.sha


def protocol(output):
    from scripts.hanguard.siren_same_backbone_study import verify
    return verify(Path(output))


def folder(output, method, task, seed):
    if method != 'siren' or task not in TASKS or seed not in SEEDS:
        raise ValueError('Unknown SIREN method/task/seed')
    return Path(output) / 'jobs' / method / task / f's{seed}'


def check_stop(output):
    if (Path(output) / 'STOP').exists():
        raise RuntimeError('SIREN comparison STOP requested')


def data(output, split, method='siren'):
    p = protocol(output)
    if method != 'siren' or split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown method or split')
    if split == 'test':
        verify_test_lock(output)
    from scripts.hanguard.siren_same_backbone_features import load_mean
    values = original._load_split(Path(p['parent']), split)
    values['mean'] = load_mean(output, split)
    if values['mean'].shape != (len(values['meta']), p['num_layers'], p['hidden_size']):
        raise ValueError('MLP means do not match frozen parent rows/layers/width')
    return values


def source_macro_scores(prediction, truth, sources, num_classes):
    """Per-layer mean of source-specific macro F1, using each source's union.

This matches sklearn f1_score(average='macro') without explicit labels,
including the author's handling of sources that do not contain every class.
    """
    pred = np.asarray(prediction, dtype=np.int64)
    if pred.ndim == 1:
        pred = pred[:, None]
    y, sources = np.asarray(truth, dtype=np.int64), np.asarray(sources)
    if pred.shape[0] != len(y) or len(y) != len(sources) or not len(y):
        raise ValueError('Prediction, truth and source rows must align and be nonempty')
    if ((pred < 0) | (pred >= num_classes)).any() or ((y < 0) | (y >= num_classes)).any():
        raise ValueError('Unexpected class in source F1')
    layer = np.arange(pred.shape[1])[None, :]
    scores = []
    for source in np.unique(sources):
        ix = sources == source
        key = layer * num_classes**2 + y[ix, None] * num_classes + pred[ix]
        cm = np.bincount(key.ravel(), minlength=pred.shape[1]*num_classes**2).reshape(-1, num_classes, num_classes)
        tp = np.diagonal(cm, axis1=1, axis2=2)
        denom = cm.sum(axis=1) + cm.sum(axis=2)
        f1 = np.divide(2*tp, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)
        scores.append(f1.sum(axis=1) / (denom > 0).sum(axis=1))
    return np.asarray(scores).mean(axis=0)


def fixed_layer_weights(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError('Expected finite validation layer scores in [0,1]')
    span = float(scores.max() - scores.min())
    weights = np.maximum(.1, (scores - scores.min()) / (span if span else 1.))
    return torch.tensor(weights, dtype=torch.float32), dict(
        strategy='validation_source_mean_macro_f1_minmax_floor_0_1',
        validation_source_mean_macro_f1=scores.tolist(), min_weight=.1,
        equal_score_fallback='all_0_1', layer_weights=weights.tolist(),
        learnable_layer_weights=False, score_split='validation')


class LayerProbes(nn.Module):
    def __init__(self, hidden, layers, classes, seed):
        super().__init__()
        self.hidden, self.layers, self.classes, self.seed = hidden, layers, classes, seed
        outputs = 1 if classes == 2 else classes
        self.weight = nn.Parameter(torch.empty(layers, outputs, hidden))
        self.bias = nn.Parameter(torch.empty(layers, outputs))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            for i in range(layers):
                linear = nn.Linear(hidden, outputs)
                nn.init.kaiming_normal_(linear.weight, mode='fan_in', nonlinearity='relu')
                nn.init.zeros_(linear.bias)
                self.weight.data[i].copy_(linear.weight)
                self.bias.data[i].copy_(linear.bias)

    def forward(self, x):
        return torch.einsum('bld,lcd->blc', x.float(), self.weight) + self.bias[None]

    def per_layer_objective(self, logits, truth, c):
        if self.classes == 2:
            loss = F.binary_cross_entropy_with_logits(logits[..., 0], truth.float()[:, None].expand(-1, self.layers), reduction='none').mean(0)
        else:
            loss = F.cross_entropy(logits.flatten(0, 1), truth[:, None].expand(-1, self.layers).reshape(-1), reduction='none').reshape(len(truth), self.layers).mean(0)
        return loss + (self.weight.abs().sum((1, 2)) + self.bias.abs().sum(1)) / float(c)

    def importance(self):
        if self.classes == 2:
            return self.weight.detach()[:, 0].abs()
        centered = self.weight.detach() - self.weight.detach().mean(1, keepdim=True)
        return centered.square().sum(1).sqrt()


class SameBackboneHead(SirenHead):
    def __init__(self, selected, weights, hidden, classes, seed, config, weighting):
        widths = list(config['hidden_layers'])
        drops = list(config['dropouts'])
        if len(widths) != len(drops) or not widths or any(v < 1 for v in widths):
            raise ValueError('One dropout is required per positive hidden width')
        super().__init__(selected, weights, hidden, classes, width=widths[0], dropout=drops[0], seed=seed,
                         weighting_metadata=weighting)
        self.actual_widths, self.actual_dropouts = widths, drops
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            modules, prev = [], self.input_dim
            for width, dropout in zip(widths, drops):
                modules += [nn.Linear(prev, width), nn.ReLU(), nn.Dropout(dropout)]
                prev = width
            modules += [nn.Linear(prev, classes)]
            self.mlp = nn.Sequential(*modules)
            for module in self.mlp:
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                    nn.init.zeros_(module.bias)

    def metadata(self):
        result = super().metadata()
        result.update(architecture='siren_same_backbone_mlp_output_sparse_concat',
            feature='raw_valid_token_mean_of_complete_layer_mlp_output',
            hidden_layers=self.actual_widths, dropout_per_hidden_layer=self.actual_dropouts,
            trainable_parameters=sum(p.numel() for p in self.parameters()))
        result.pop('dropout', None)
        return result


def _probe_predict(model, values, indices, device, size):
    logits = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), size):
            ix = indices[start:start+size]
            x = torch.from_numpy(np.asarray(values['mean'][ix], dtype=np.float32)).to(device)
            if not torch.isfinite(x).all():
                raise ValueError('Nonfinite MLP output mean')
            logits.append(model(x).cpu().numpy())
    return np.concatenate(logits)


def fit_probe_c(output, task, seed, c, train, val, device, p):
    dest = folder(output, 'siren', task, seed)
    path, latest = dest / f'probes_C{c:g}.pt', dest / f'probes_C{c:g}_latest.pt'
    identity = dict(protocol_sha256=sha(Path(output)/'protocol.json'), task=task, seed=seed, C=c)
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError('Saved probe identity mismatch')
        return saved
    layers, classes = p['num_layers'], 2 if task == 'binary' else 5
    model = LayerProbes(p['hidden_size'], layers, classes, seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p['siren']['probe_lr'])
    tr, vr = rows_for(train, task), rows_for(val, task)
    yv, sources = targets(val, task)[vr], val['meta'].iloc[vr].source.to_numpy()
    scores, epochs = np.full(layers, -math.inf), np.zeros(layers, dtype=np.int64)
    best_w, best_b = model.weight.detach().cpu().clone(), model.bias.detach().cpu().clone()
    active, history, completed = np.ones(layers, dtype=bool), [], 0
    if latest.exists():
        old = torch.load(latest, map_location='cpu', weights_only=True)
        if any(old.get(k) != v for k, v in identity.items()):
            raise ValueError('Resumed probe identity mismatch')
        model.load_state_dict(old['state']); optimizer.load_state_dict(old['optimizer'])
        scores, epochs, active = np.asarray(old['best_scores']), np.asarray(old['best_epochs']), np.asarray(old['active'])
        best_w, best_b, history, completed = old['best_weight'], old['best_bias'], old['history'], old['epoch']
    cfg = p['siren']
    for epoch in range(completed+1, cfg['probe_max_epochs']+1):
        if not active.any():
            break
        model.train(); objective = 0.
        for ix in original.macro_batches(tr, seed, epoch, cfg['probe_batch']):
            check_stop(output)
            x = torch.from_numpy(np.asarray(train['mean'][ix], dtype=np.float32)).to(device)
            y = torch.as_tensor(targets(train, task)[ix], dtype=torch.long, device=device)
            layer_loss = model.per_layer_objective(model(x), y, c)
            # Sum independent layer objectives: each Adam coordinate receives
            # exactly its own layer's gradient, rather than a 1/L rescaling.
            loss = layer_loss[torch.as_tensor(active, device=device)].sum()
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite sparse probe objective')
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
            objective += float(layer_loss.detach().cpu().numpy()[active].mean())*len(ix)
        logits = _probe_predict(model, val, vr, device, cfg['probe_batch'])
        prediction = (logits[..., 0] >= 0).astype(int) if classes == 2 else logits.argmax(-1)
        current = source_macro_scores(prediction, yv, sources, classes)
        improved = active & (current > scores)
        scores[improved], epochs[improved] = current[improved], epoch
        best_w[improved], best_b[improved] = model.weight.detach().cpu()[improved], model.bias.detach().cpu()[improved]
        if epoch >= cfg['probe_min_epochs']:
            active &= (epoch - epochs) < cfg['probe_patience']
        history.append(dict(epoch=epoch, objective_mean_active=objective/len(tr),
            validation_source_macro_f1=current.tolist(), active_layers=int(active.sum())))
        original.atomic_save(latest, dict(**identity, state=original._cpu(model.state_dict()),
            optimizer=original._cpu(optimizer.state_dict()), best_scores=scores.tolist(), best_epochs=epochs.tolist(),
            active=active.tolist(), best_weight=best_w, best_bias=best_b, epoch=epoch, history=history))
        write(dest/'probe_progress.json', dict(state='fitting_probes', task=task, seed=seed, C=c,
            epoch=epoch, max_epochs=cfg['probe_max_epochs'], active_layers=int(active.sum()),
            mean_best_source_macro_f1=float(scores.mean()), updated_unix=time.time()))
    model.weight.data.copy_(best_w.to(device)); model.bias.data.copy_(best_b.to(device))
    saved = dict(**identity, weight=best_w, bias=best_b, importance=model.importance().cpu(),
        best_scores=scores.tolist(), best_epochs=epochs.tolist(), history=history,
        objective='binary_BCE_or_fiveclass_softmax_CE_plus_all_coefficient_and_bias_L1_over_C',
        checkpoint_selection='independent_layer_validation_source_mean_macro_f1_strict_improvement')
    original.atomic_save(path, saved)
    del model, optimizer
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return saved


def fit_selector(output, task, seed, train, val, device, p):
    dest = folder(output, 'siren', task, seed)
    path = dest/'selector.pt'
    identity = dict(protocol_sha256=sha(Path(output)/'protocol.json'), task=task, seed=seed)
    if path.exists():
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError('Selector identity mismatch')
        for name, digest in saved['probe_artifacts'].items():
            if sha(name) != digest:
                raise ValueError('Selected probe artifact changed')
        return saved
    candidates = [fit_probe_c(output, task, seed, c, train, val, device, p) for c in p['siren']['C_candidates']]
    scores = np.asarray([v['best_scores'] for v in candidates])
    winner = scores.argmax(0)
    chosen = scores[winner, np.arange(p['num_layers'])]
    weights, meta = fixed_layer_weights(chosen)
    importance = torch.stack([v['importance'] for v in candidates])[torch.tensor(winner), torch.arange(p['num_layers'])]
    artifacts = {str((dest/f'probes_C{c:g}.pt').resolve()):sha(dest/f'probes_C{c:g}.pt') for c in p['siren']['C_candidates']}
    saved = dict(**identity, importance=importance, layer_weights=weights, weighting_metadata=meta,
        C_candidates=p['siren']['C_candidates'], selected_C_per_layer=[p['siren']['C_candidates'][i] for i in winner],
        selected_validation_scores=chosen.tolist(), probe_artifacts=artifacts,
        multiclass_adaptation='softmax_CE_and_class_centered_weight_L2_importance' if task == 'category' else None)
    original.atomic_save(path, saved)
    return saved


def selection(output, method, task, seed):
    dest = folder(output, method, task, seed)
    saved = read(dest/'selection.json')
    identity = dict(protocol_sha256=sha(Path(output)/'protocol.json'), method=method, task=task, seed=seed)
    if any(saved.get(k) != v for k, v in identity.items()):
        raise ValueError('SIREN selection identity mismatch')
    for name, digest in saved['artifacts'].items():
        if not Path(name).resolve().is_relative_to(dest.resolve()) or sha(name) != digest:
            raise ValueError('SIREN selected artifact changed: '+name)
    if seed != 42:
        lock = read(Path(output)/'configurations'/f'siren_{task}.json')
        if (lock.get('protocol_sha256') != saved['protocol_sha256'] or lock.get('configuration') != saved['configuration']
                or lock.get('pilot_selection_sha256') != sha(folder(output, method, task, 42)/'selection.json')):
            raise ValueError('Replicate configuration does not match the pilot lock')
    return saved


def publish_pilot_configuration(output, method, task, selected):
    path = Path(output)/'configurations'/f'siren_{task}.json'
    value = dict(protocol_sha256=sha(Path(output)/'protocol.json'), method=method, task=task,
        configuration=selected['configuration'], pilot_selection_sha256=sha(folder(output, method, task, 42)/'selection.json'),
        selection_scope='seed42_validation_only')
    if path.exists():
        if read(path) != value:
            raise ValueError('Locked pilot configuration changed')
    else:
        write(path, value)
    return value


def config_lock(output, method, task):
    value = read(Path(output)/'configurations'/f'siren_{task}.json')
    pilot = selection(output, method, task, 42)
    if (value.get('protocol_sha256') != sha(Path(output)/'protocol.json')
            or value.get('configuration') != pilot['configuration']
            or value.get('pilot_selection_sha256') != sha(folder(output, method, task, 42)/'selection.json')):
        raise ValueError('Pilot configuration lock changed')
    return value


def fit(output, method, task, seed, device='cpu'):
    output = Path(output).resolve(); p = protocol(output)
    dest = folder(output, method, task, seed); dest.mkdir(parents=True, exist_ok=True)
    with pooling.locked(dest/'.job_lock', nonblocking=True):
        if (dest/'selection.json').exists():
            saved = selection(output, method, task, seed)
            if seed == 42:
                publish_pilot_configuration(output, method, task, saved)
            return saved
        configs = configurations(p) if seed == 42 else [config_lock(output, method, task)['configuration']]
        train, val = data(output, 'train', method), data(output, 'validation', method)
        selector = fit_selector(output, task, seed, train, val, device, p)
        candidates = [fit_candidate(output, task, seed, config, index, selector, train, val, device, p)
                      for index, config in enumerate(configs)]
        winner = max(range(len(candidates)), key=lambda i:(candidates[i]['best_source_mean_macro_f1'],
                     -candidates[i]['best_validation_ce'], -i))
        checkpoint = torch.load(dest/'candidates'/f'c{winner:03d}'/'best_head.pt', map_location='cpu', weights_only=True)
        model = make_head(p['hidden_size'], 2 if task == 'binary' else 5, seed, configs[winner], selector).to(device)
        model.load_state_dict(checkpoint['state'])
        vr = rows_for(val, task)
        logits = predict([model], val, vr, method, p['settings'], device, output)[0]
        probabilities = original._probabilities(logits)
        threshold = original.accuracy_threshold(targets(val, task)[vr], probabilities[:, 1]) if task == 'binary' else None
        frame = val['meta'].iloc[vr][['base_id', 'group_id', 'source', 'label', 'prompt_tokens']].copy()
        frame['gold_label'] = targets(val, task)[vr] + (1 if task == 'category' else 0)
        frame['category_id'] = val['labels']['categories'][vr]
        frame['prediction'] = ((probabilities[:, 1] >= threshold).astype(int) if task == 'binary'
                               else logits.argmax(-1)+1)
        for c in range(logits.shape[1]):
            frame[f'logit_{c}'] = logits[:, c]
            frame[f'probability_{c}'] = probabilities[:, c]
        original._save_frame(dest/'validation_predictions.parquet', frame)
        original.atomic_save(dest/'selected_head.pt', dict(protocol_sha256=sha(output/'protocol.json'),
            method=method, task=task, seed=seed, state=checkpoint['state'], selector=selector,
            configuration=configs[winner], head_metadata=model.metadata()))
        artifacts = {str((dest/name).resolve()):sha(dest/name) for name in
                     ('selected_head.pt', 'selector.pt', 'validation_predictions.parquet')}
        artifacts.update(selector['probe_artifacts'])
        saved = dict(complete=True, protocol_sha256=sha(output/'protocol.json'), method=method, task=task, seed=seed,
            configuration=configs[winner], candidate_configurations=configs,
            candidate_source_mean_macro_f1=[v['best_source_mean_macro_f1'] for v in candidates],
            winner=winner, best_epoch=candidates[winner]['best_epoch'],
            threshold=threshold, training_rows=len(rows_for(train, task)), validation_rows=len(vr),
            artifacts=artifacts, head_metadata=model.metadata(),
            selection_scope='validation_only', formal_test_opened=False,
            source_mean_macro_f1_selection=True)
        write(dest/'selection.json', saved)
        if seed == 42:
            publish_pilot_configuration(output, method, task, saved)
        write(dest/'progress.json', dict(state='selected', task=task, seed=seed, updated_unix=time.time()))
        return saved


def _locked_artifacts(output):
    artifacts = {}
    for task in TASKS:
        for seed in SEEDS:
            dest = folder(output, 'siren', task, seed)
            selected = selection(output, 'siren', task, seed)
            artifacts.update(selected['artifacts'])
            artifacts[str((dest/'selection.json').resolve())] = sha(dest/'selection.json')
        config_lock(output, 'siren', task)
        path = Path(output)/'configurations'/f'siren_{task}.json'
        artifacts[str(path.resolve())] = sha(path)
    return artifacts


def verify_test_lock(output):
    output = Path(output).resolve(); protocol(output)
    lock = read(output/'selection_lock.json')
    if (lock.get('complete') is not True or lock.get('formal_heads') != 6
            or lock.get('protocol_sha256') != sha(output/'protocol.json')
            or lock.get('artifacts') != _locked_artifacts(output)):
        raise ValueError('All six SIREN selections/configurations must be locked before test access')
    return lock


def lock_selections(output):
    output = Path(output).resolve(); protocol(output)
    if any(not (folder(output, 'siren', task, seed)/'selection.json').exists() for task in TASKS for seed in SEEDS):
        return None
    artifacts = _locked_artifacts(output)
    if not (output/'selection_lock.json').exists():
        write(output/'selection_lock.json', dict(complete=True, formal_heads=6,
            protocol_sha256=sha(output/'protocol.json'), artifacts=artifacts, locked_unix=time.time(), test_opened=False))
    return verify_test_lock(output)


def evaluate(output, method, task, seed, device='cpu'):
    output = Path(output).resolve(); verify_test_lock(output); p = protocol(output)
    dest = folder(output, method, task, seed)
    with pooling.locked(dest/'.job_lock', nonblocking=True):
        if (dest/'test_results.json').exists():
            result = read(dest/'test_results.json')
            if (result.get('selection_lock_sha256') != sha(output/'selection_lock.json')
                    or result.get('prediction_sha256') != sha(dest/'test_predictions.parquet')):
                raise ValueError('Saved SIREN test result changed')
            return result
        selected = selection(output, method, task, seed)
        saved = torch.load(dest/'selected_head.pt', map_location='cpu', weights_only=True)
        test = data(output, 'test', method); indices = rows_for(test, task)
        model = make_head(p['hidden_size'], 2 if task == 'binary' else 5, seed, saved['configuration'], saved['selector']).to(device)
        model.load_state_dict(saved['state'])
        logits = predict([model], test, indices, method, p['settings'], device, output)[0]
        probs, truth = original._probabilities(logits), targets(test, task)[indices]
        frame = test['meta'].iloc[indices][['base_id', 'group_id', 'source', 'label', 'prompt_tokens']].copy()
        frame['gold_label'] = truth + (1 if task == 'category' else 0)
        frame['category_id'] = test['labels']['categories'][indices]
        frame['prediction'] = ((probs[:, 1] >= selected['threshold']).astype(int) if task == 'binary'
                               else logits.argmax(-1)+1)
        for c in range(logits.shape[1]):
            frame[f'logit_{c}'], frame[f'probability_{c}'] = logits[:, c], probs[:, c]
        if task == 'binary':
            metrics = original.binary_metrics(truth, probs[:, 1], selected['threshold'])
            fixed = original.binary_metrics(truth, probs[:, 1], .5)
            metrics['macro_f1'] = original.multiclass_metrics(truth, (probs[:, 1] >= selected['threshold']).astype(int), range(2))['macro_f1']
        else:
            metrics = original.multiclass_metrics(truth+1, logits.argmax(-1)+1, range(1, 6)); fixed = None
        original._save_frame(dest/'test_predictions.parquet', frame)
        result = dict(complete=True, protocol_sha256=sha(output/'protocol.json'),
            selection_lock_sha256=sha(output/'selection_lock.json'), method=method, task=task, seed=seed,
            rows=len(indices), metrics=metrics, fixed_threshold_05=fixed,
            validation_threshold=selected['threshold'], configuration=saved['configuration'],
            head_metadata=saved['head_metadata'], prediction_sha256=sha(dest/'test_predictions.parquet'))
        write(dest/'test_results.json', result)
        write(dest/'progress.json', dict(state='test_complete', task=task, seed=seed, updated_unix=time.time()))
        return result


def summarize(output):
    output = Path(output).resolve(); p = protocol(output)
    rows, per_seed, complete = [], {}, True
    for task in TASKS:
        values = []
        for seed in SEEDS:
            dest = folder(output, 'siren', task, seed)/'test_results.json'
            if not dest.exists():
                complete = False; continue
            value = read(dest); values.append(value); per_seed[f'siren/{task}/{seed}'] = value
        if len(values) == 3:
            metrics = {}
            for name in ('accuracy', 'macro_f1', 'f1', 'auroc', 'fpr', 'recall', 'precision'):
                if all(v['metrics'].get(name) is not None for v in values):
                    a = np.array([v['metrics'][name] for v in values])
                    metrics[name] = dict(mean=float(a.mean()), sample_std=float(a.std(ddof=1)), values=a.tolist())
            rows.append(dict(method='siren', task=task, seeds=list(SEEDS), metrics=metrics))
    result = dict(schema=p['schema'], complete=complete, protocol_sha256=sha(output/'protocol.json'),
        formal_heads_completed=len(per_seed), formal_heads_total=6, aggregate=rows, per_seed=per_seed,
        provenance='Same frozen backbone SIREN method adaptation; not author released checkpoint')
    write(output/'results.json', result)
    return result


def configurations(p):
    return [dict(eta=eta, **copy.deepcopy(config)) for eta in p['siren']['eta_candidates']
            for config in p['siren']['head_candidates']]


def make_head(hidden, classes, seed, config, selector):
    return SameBackboneHead(select_neurons(selector['importance'], config['eta']),
        selector['layer_weights'], hidden, classes, seed, config, selector['weighting_metadata'])


def train_epoch(head, optimizer, values, indices, task, cfg, device, seed, epoch, output):
    total = 0.
    for step, macro in enumerate(original.macro_batches(indices, seed, epoch, cfg['effective_batch'])):
        check_stop(output)
        head.train(); optimizer.zero_grad(set_to_none=True)
        for micro, start in enumerate(range(0, len(macro), cfg['mean_batch'])):
            ix = macro[start:start+cfg['mean_batch']]
            original._set_seed(original._step_seed(seed, epoch, step, micro), device)
            x = torch.from_numpy(np.asarray(values['mean'][ix], dtype=np.float32)).to(device)
            y = torch.as_tensor(targets(values, task)[ix], dtype=torch.long, device=device)
            loss = F.cross_entropy(head(x), y, reduction='sum')/len(macro)
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite SIREN head objective')
            loss.backward(); total += float(loss.detach())*len(macro)
        if cfg.get('grad_clip') is not None:
            torch.nn.utils.clip_grad_norm_(head.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
        optimizer.step()
    return total/len(indices)


def fit_candidate(output, task, seed, config, index, selector, train, val, device, p):
    dest = folder(output, 'siren', task, seed)/'candidates'/f'c{index:03d}'
    dest.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol_sha256=sha(Path(output)/'protocol.json'), method='siren',
        task=task, seed=seed, configuration=config, selector_sha256=sha(folder(output, 'siren', task, seed)/'selector.pt'))
    summary, latest = dest/'result.json', dest/'latest.pt'
    if summary.exists():
        saved = read(summary)
        if any(saved.get(k) != v for k, v in identity.items()) or sha(dest/'best_head.pt') != saved['checkpoint_sha256']:
            raise ValueError('Candidate identity/checkpoint changed')
        return saved
    classes = 2 if task == 'binary' else 5
    model = make_head(p['hidden_size'], classes, seed, config, selector).to(device)
    cfg = p['settings']
    optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'], weight_decay=cfg['weight_decay'])
    tr, vr = rows_for(train, task), rows_for(val, task)
    truth, sources = targets(val, task)[vr], val['meta'].iloc[vr].source.to_numpy()
    best, best_ce, best_epoch, best_state, completed, history = -math.inf, math.inf, 0, None, 0, []
    if latest.exists():
        saved = torch.load(latest, map_location='cpu', weights_only=True)
        if any(saved.get(k) != v for k, v in identity.items()):
            raise ValueError('Resumed head identity mismatch')
        model.load_state_dict(saved['state']); optimizer.load_state_dict(saved['optimizer'])
        best, best_ce, best_epoch, best_state = saved['best_score'], saved['best_ce'], saved['best_epoch'], saved['best_state']
        completed, history = saved['epoch'], saved['history']
    started = time.monotonic()
    for epoch in range(completed+1, cfg['max_epochs']+1):
        if completed >= cfg['epochs'] and completed-best_epoch >= cfg['patience']:
            break
        loss = train_epoch(model, optimizer, train, tr, task, cfg, device, seed, epoch, output)
        logits = predict([model], val, vr, 'siren', cfg, device, output)[0]
        score = float(source_macro_scores(logits.argmax(-1), truth, sources, classes)[0])
        ce = float(F.cross_entropy(torch.from_numpy(logits), torch.from_numpy(truth)))
        if score > best:
            best, best_ce, best_epoch, best_state = score, ce, epoch, original._cpu(model.state_dict())
        completed = epoch
        history.append(dict(epoch=epoch, training_ce=loss, validation_ce=ce, validation_source_mean_macro_f1=score))
        original.atomic_save(latest, dict(**identity, state=original._cpu(model.state_dict()),
            optimizer=original._cpu(optimizer.state_dict()), best_score=best, best_ce=best_ce,
            best_epoch=best_epoch, best_state=best_state, epoch=epoch, history=history))
        write(folder(output, 'siren', task, seed)/'progress.json', dict(state='fitting_head_candidate',
            task=task, seed=seed, candidate=index, configuration=config, epoch=epoch,
            max_epochs=cfg['max_epochs'], best_source_mean_macro_f1=best,
            elapsed_seconds=time.monotonic()-started, updated_unix=time.time()))
    original.atomic_save(dest/'best_head.pt', dict(**identity, state=best_state,
        head_metadata=model.metadata(), best_epoch=best_epoch))
    saved = dict(**identity, complete=True, best_source_mean_macro_f1=best,
        best_validation_ce=best_ce, best_epoch=best_epoch, completed_epochs=completed,
        checkpoint_sha256=sha(dest/'best_head.pt'), history=history,
        checkpoint_selection='validation_source_mean_macro_f1_strict_improvement')
    write(summary, saved)
    del model, optimizer
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return saved
