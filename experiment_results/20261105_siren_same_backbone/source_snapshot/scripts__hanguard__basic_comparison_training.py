"""Validation-selected basic CAML, Query2Label and SIREN comparisons.

The completed parent is read-only. A four-candidate pilot on seed 42 chooses
one configuration per method/task, then seeds 43 and 44 use that choice.
All eighteen final selections are locked before any new test evaluation.
"""
from __future__ import annotations

import math
import copy
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from scripts.hanguard import clean_ablation_training as original
from scripts.hanguard import paper_pooling_controls as pooling
from scripts.hanguard.basic_comparison_heads import CAMLHead, Query2LabelHead
from scripts.hanguard.basic_comparison_siren import (
    SirenHead, SirenLayerProbes, select_neurons, layer_weights)


METHODS = ('caml', 'query2label', 'siren')
TASKS = ('binary', 'category')
SEEDS = (42, 43, 44)
read, write, sha = pooling.read, pooling.write, pooling.sha


def protocol(output):
    from scripts.hanguard.basic_comparison_study import verify
    return verify(output)


def folder(output, method, task, seed):
    if method not in METHODS or task not in TASKS or seed not in SEEDS:
        raise ValueError('Unknown method, task or seed')
    return Path(output) / 'jobs' / method / task / f's{seed}'


def check_stop(output):
    if (Path(output) / 'STOP').exists():
        raise RuntimeError('Basic comparison STOP requested')


def verify_test_lock(output):
    output = Path(output)
    p = protocol(output)
    lock = read(output / 'selection_lock.json')
    if (not lock.get('complete') or lock.get('formal_heads') != 18
            or lock.get('protocol_sha256') != sha(output / 'protocol.json')):
        raise ValueError('All eighteen selections must be locked before test access')
    expected = {}
    for method in METHODS:
        for task in TASKS:
            for seed in SEEDS:
                item = selection(output, method, task, seed)
                expected.update(item['artifacts'])
                path = folder(output, method, task, seed) / 'selection.json'
                expected[str(path.resolve())] = sha(path)
            config_lock(output, method, task)
            path = output / 'configurations' / f'{method}_{task}.json'
            expected[str(path.resolve())] = sha(path)
    if lock.get('artifacts') != expected:
        raise ValueError('Test lock does not bind all eighteen selections and six configurations')
    for name, digest in lock['artifacts'].items():
        path = Path(name).resolve()
        if not path.is_relative_to(output.resolve()) or sha(path) != digest:
            raise ValueError('Selected comparison artifact changed: ' + name)
    return lock


def data(output, split, method):
    p = protocol(output)
    if split not in ('train', 'validation', 'test'):
        raise ValueError('Unknown split')
    if split == 'test':
        verify_test_lock(output)
    result = original._load_split(Path(p['parent']), split)
    if method == 'siren':
        from scripts.hanguard.basic_comparison_features import load_mean
        result['mean'] = load_mean(output, split)
        if result['mean'].shape != (len(result['meta']), 32, result['hidden_size']):
            raise ValueError('Residual means and parent token rows differ')
    return result


def rows_for(values, task):
    return np.arange(len(values['meta'])) if task == 'binary' else np.flatnonzero(values['labels']['typed'])


def targets(values, task):
    return values['labels']['binary'] if task == 'binary' else values['labels']['categories'] - 1


def batch(values, indices, method, device, cfg):
    if method == 'siren':
        x = np.asarray(values['mean'][indices], dtype=np.float32)
        if not np.isfinite(x).all():
            raise ValueError('Nonfinite SIREN mean features')
        return (torch.from_numpy(x).to(device),)
    return pooling.token_batch(values, indices, device, cfg['pad_multiple'])


def micro_batches(indices, values, method, cfg):
    if method == 'siren':
        for start in range(0, len(indices), cfg['mean_batch']):
            yield indices[start:start + cfg['mean_batch']]
    else:
        yield from original.micro_batches(indices, values['lengths'], cfg['token_budget'],
                                          cfg['max_micro'], cfg['pad_multiple'])


def configurations(method, p):
    if method == 'siren':
        return [dict(lr=.001, l1=l1, eta=eta, width=512)
                for l1 in p['siren']['l1_candidates'] for eta in p['siren']['eta_candidates']]
    return [dict(lr=lr, width=128, **({'kernel_size': 3} if method == 'caml' else {}))
            for lr in p['token_learning_rates']]


def config_lock(output, method, task):
    path = Path(output) / 'configurations' / f'{method}_{task}.json'
    value = read(path)
    selected = selection(output, method, task, 42)
    if (value['protocol_sha256'] != sha(Path(output) / 'protocol.json')
            or value['pilot_selection_sha256'] != sha(folder(output, method, task, 42) / 'selection.json')
            or value['configuration'] != selected['configuration']):
        raise ValueError('Validation pilot configuration changed')
    return value


def publish_pilot_configuration(output, method, task, selected):
    path = Path(output) / 'configurations' / f'{method}_{task}.json'
    path.parent.mkdir(exist_ok=True)
    value = dict(protocol_sha256=sha(Path(output)/'protocol.json'),method=method,task=task,
        configuration=selected['configuration'],
        pilot_selection_sha256=sha(folder(output,method,task,42)/'selection.json'),
        selection_scope='seed42_validation_only')
    if path.exists():
        previous = read(path)
        if any(previous.get(k) != v for k,v in value.items()):
            raise ValueError('Locked pilot configuration changed')
    else:
        write(path,dict(value,updated_unix=time.time()))
    return value


def _probe_predict(probes, values, indices, task, device, size=128):
    result = []
    probes.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), size):
            selected = indices[start:start + size]
            x = torch.from_numpy(np.asarray(values['mean'][selected], dtype=np.float32)).to(device)
            result.append(probes(x).cpu().numpy())
    return np.concatenate(result)


def fit_selector(output, task, seed, l1, train, val, device, p):
    """Fit L1 probes using training labels, choose each layer by validation CE."""
    job = folder(output, 'siren', task, seed)
    dest = job / f'probes_l1_{l1:g}.pt'
    if dest.exists():
        saved = torch.load(dest, map_location='cpu', weights_only=True)
        if (saved['protocol_sha256'] != sha(Path(output) / 'protocol.json')
                or (saved.get('task'),saved.get('seed'),saved.get('l1')) != (task,seed,l1)):
            raise ValueError('Probe checkpoint belongs to another comparison')
        return saved
    num_classes = 2 if task == 'binary' else 5
    model = SirenLayerProbes(train['hidden_size'], num_classes, seed=seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=p['siren']['probe_lr'])
    tr, vr = rows_for(train, task), rows_for(val, task)
    best_ce = np.full(32, np.inf)
    best_epoch = np.zeros(32, dtype=np.int64)
    best_weight, best_bias = model.weight.detach().cpu().clone(), model.bias.detach().cpu().clone()
    history = []
    latest = job / f'probes_l1_{l1:g}_latest.pt'
    completed = 0
    if latest.exists():
        previous = torch.load(latest, map_location='cpu', weights_only=True)
        if (previous['protocol_sha256'] != sha(Path(output) / 'protocol.json')
                or (previous.get('task'),previous.get('seed'),previous.get('l1')) != (task,seed,l1)):
            raise ValueError('Resumed probe identity mismatch')
        model.load_state_dict(previous['state']); optimizer.load_state_dict(previous['optimizer'])
        best_ce = np.asarray(previous['best_ce']); best_epoch = np.asarray(previous['best_epoch'])
        best_weight, best_bias = previous['best_weight'], previous['best_bias']
        history, completed = previous['history'], previous['epoch']
    for epoch in range(completed + 1, p['siren']['probe_max_epochs'] + 1):
        model.train(); total_loss = 0.
        for step, indices in enumerate(original.macro_batches(tr, seed, epoch, 128)):
            check_stop(output)
            original._set_seed(original._step_seed(seed, epoch, step, 0), device)
            x = torch.from_numpy(np.asarray(train['mean'][indices], dtype=np.float32)).to(device)
            y = torch.as_tensor(targets(train, task)[indices], device=device, dtype=torch.long)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, num_classes), y[:, None].expand(-1, 32).reshape(-1))
            loss = loss + model.l1_penalty(l1, include_bias=False)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step(); total_loss += float(loss.detach()) * len(indices)
        logits = _probe_predict(model, val, vr, task, device)
        truth = targets(val, task)[vr]
        tensor = torch.from_numpy(logits)
        ce = F.cross_entropy(tensor.reshape(-1, num_classes),
            torch.from_numpy(np.repeat(truth, 32)), reduction='none').reshape(len(vr), 32).mean(0).numpy()
        improved = ce < best_ce
        best_ce[improved] = ce[improved]; best_epoch[improved] = epoch
        best_weight[improved] = model.weight.detach().cpu()[improved]
        best_bias[improved] = model.bias.detach().cpu()[improved]
        history.append(dict(epoch=epoch, training_objective=total_loss / len(tr),
                            mean_validation_ce=float(ce.mean()), improved_layers=int(improved.sum())))
        original.atomic_save(latest, dict(protocol_sha256=sha(Path(output) / 'protocol.json'),task=task,seed=seed,l1=l1,
            state=original._cpu(model.state_dict()), optimizer=original._cpu(optimizer.state_dict()),
            best_weight=best_weight, best_bias=best_bias, best_ce=best_ce.tolist(),
            best_epoch=best_epoch.tolist(), epoch=epoch, history=history))
        write(job / 'probe_progress.json', dict(state='fitting_probes', l1=l1, epoch=epoch,
            max_epochs=p['siren']['probe_max_epochs'], mean_validation_ce=float(ce.mean()), updated_unix=time.time()))
        if epoch >= p['siren']['probe_min_epochs'] and epoch - int(best_epoch.max()) >= 5:
            break
    model.weight.data.copy_(best_weight.to(device)); model.bias.data.copy_(best_bias.to(device))
    logits = _probe_predict(model, val, vr, task, device)
    scores = [original.multiclass_metrics(targets(val, task)[vr], logits[:, layer].argmax(-1),
                                         range(num_classes))['macro_f1'] for layer in range(32)]
    weights, weighting_meta = layer_weights(scores, return_metadata=True)
    saved = dict(protocol_sha256=sha(Path(output) / 'protocol.json'),task=task,seed=seed,l1=l1,
        weight=best_weight, bias=best_bias, layer_weights=weights.cpu(), weighting_metadata=weighting_meta,
        best_validation_ce=best_ce.tolist(), best_epoch=best_epoch.tolist(), history=history,
        importance=model.probe_importance().cpu(), probe_metadata=model.metadata(),
        adaptation='FP32 Adam softmax probes with L1 on coefficients; validation-only selection')
    original.atomic_save(dest, saved)
    del model, optimizer
    if str(device).startswith('cuda'): torch.cuda.empty_cache()
    return saved


def make_head(method, hidden, classes, seed, config, p, selector=None):
    shared = dict(hidden_size=hidden, width=config['width'], num_classes=classes,
                  dropout=p['settings']['dropout'], seed=seed)
    if method == 'caml':
        return CAMLHead(**shared, kernel_size=config['kernel_size'])
    if method == 'query2label':
        return Query2LabelHead(**shared, nheads=4, decoder_layers=2, ffn_width=512)
    if selector is None:
        raise ValueError('SIREN requires training/validation-fitted neuron selection')
    selected = select_neurons(selector['importance'], config['eta'])
    return SirenHead(selected, selector['layer_weights'], **shared,
                     weighting_metadata=selector['weighting_metadata'])


def predict(heads, values, indices, method, cfg, device, output=None):
    collected = [[] for _ in heads]
    for model in heads: model.eval()
    with torch.inference_mode():
        for selected in micro_batches(indices, values, method, cfg):
            if output is not None: check_stop(output)
            features = batch(values, selected, method, device, cfg)
            for i, model in enumerate(heads):
                logits = model(*features)
                if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite baseline logits')
                collected[i].append(logits.cpu().numpy())
    return [np.concatenate(items) for items in collected]


def train_epoch(heads, optimizers, values, indices, method, task, cfg, device, seed, epoch, output):
    losses = np.zeros(len(heads))
    for step, macro in enumerate(original.macro_batches(indices, seed, epoch, cfg['effective_batch'])):
        check_stop(output)
        for model, optimizer in zip(heads, optimizers):
            model.train(); optimizer.zero_grad(set_to_none=True)
        for micro, selected in enumerate(micro_batches(macro, values, method, cfg)):
            features = batch(values, selected, method, device, cfg)
            truth = torch.as_tensor(targets(values, task)[selected], dtype=torch.long, device=device)
            for i, model in enumerate(heads):
                original._set_seed(original._step_seed(seed, epoch, step, micro), device)
                loss = F.cross_entropy(model(*features), truth, reduction='sum') / len(macro)
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite baseline loss')
                loss.backward(); losses[i] += float(loss.detach()) * len(macro)
        for model, optimizer in zip(heads, optimizers):
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'], error_if_nonfinite=True)
            optimizer.step()
    return (losses / len(indices)).tolist()


def extension(history, best_epochs, budget, maximum):
    if budget >= maximum or len(history) < 3: return None
    previous, current = history[-3]['validation_ce'], history[-1]['validation_ce']
    moving = [i for i, (a,b) in enumerate(zip(previous,current))
              if best_epochs[i] == history[-1]['epoch'] and (a-b)/max(abs(a),1e-12) >= .002]
    return dict(previous=budget, budget=min(24 if budget < 24 else 40, maximum),
                candidates=moving) if moving else None


def selection(output, method, task, seed):
    dest = folder(output, method, task, seed)
    saved = read(dest / 'selection.json')
    if (saved.get('protocol_sha256') != sha(Path(output) / 'protocol.json')
            or saved.get('method') != method or saved.get('task') != task or saved.get('seed') != seed):
        raise ValueError('Baseline selection identity changed')
    for name, digest in saved['artifacts'].items():
        if not Path(name).resolve().is_relative_to(dest.resolve()) or sha(name) != digest:
            raise ValueError('Baseline selection artifact changed: ' + name)
    if seed != 42:
        path = Path(output) / 'configurations' / f'{method}_{task}.json'
        config = read(path)
        if (config.get('protocol_sha256') != saved['protocol_sha256']
                or config.get('configuration') != saved['configuration']
                or config.get('pilot_selection_sha256') != sha(folder(output,method,task,42)/'selection.json')):
            raise ValueError('Final seed configuration differs from locked validation pilot')
    return saved


def fit(output, method, task, seed, device='cpu'):
    output = Path(output).resolve(); p = protocol(output); dest = folder(output, method, task, seed)
    dest.mkdir(parents=True, exist_ok=True)
    with pooling.locked(dest / '.job_lock', nonblocking=True):
        if (dest / 'selection.json').exists():
            saved = selection(output, method, task, seed)
            if seed == 42: publish_pilot_configuration(output,method,task,saved)
            return saved
        train, val = data(output, 'train', method), data(output, 'validation', method)
        tr, vr = rows_for(train, task), rows_for(val, task)
        configs = configurations(method, p) if seed == 42 else [config_lock(output, method, task)['configuration']]
        selectors = {}
        if method == 'siren':
            for c in configs:
                if c['l1'] not in selectors:
                    selectors[c['l1']] = fit_selector(output, task, seed, c['l1'], train, val, device, p)
        heads = [make_head(method, train['hidden_size'], 2 if task == 'binary' else 5, seed, c, p,
                           selectors.get(c.get('l1'))).to(device) for c in configs]
        cfg = dict(p['settings'])
        optimizers = [torch.optim.AdamW(model.parameters(), lr=c['lr'], weight_decay=cfg['weight_decay'])
                      for model,c in zip(heads, configs)]
        best = [math.inf] * len(heads); epochs = [0] * len(heads); states = [None] * len(heads)
        completed, budget, history, extensions = 0, cfg['epochs'], [], []
        latest = dest / 'latest.pt'
        if latest.exists():
            saved = torch.load(latest, map_location='cpu', weights_only=True)
            if (saved['protocol_sha256'] != sha(output / 'protocol.json') or saved['configs'] != configs
                    or (saved.get('method'),saved.get('task'),saved.get('seed')) != (method,task,seed)):
                raise ValueError('Baseline resume identity differs')
            for model, state in zip(heads,saved['states']): model.load_state_dict(state)
            for optimizer, state in zip(optimizers,saved['optimizers']): optimizer.load_state_dict(state)
            best, epochs, states = saved['best'], saved['best_epochs'], saved['best_states']
            completed, budget, history, extensions = saved['epoch'], saved['budget'], saved['history'], saved['extensions']
        started = time.monotonic()
        while completed < budget:
            epoch = completed + 1
            losses = train_epoch(heads, optimizers, train, tr, method, task, cfg, device, seed, epoch, output)
            logits = predict(heads, val, vr, method, cfg, device, output)
            ce = [float(F.cross_entropy(torch.from_numpy(v), torch.from_numpy(targets(val,task)[vr]))) for v in logits]
            for i,v in enumerate(ce):
                if v < best[i]:
                    best[i], epochs[i], states[i] = v, epoch, copy.deepcopy(original._cpu(heads[i].state_dict()))
            completed = epoch
            history.append(dict(epoch=epoch, training_ce=losses, validation_ce=ce))
            if completed == budget:
                extra = extension(history, epochs, budget, cfg['max_epochs'])
                if extra: extensions.append(extra); budget = extra['budget']
            original.atomic_save(latest, dict(protocol_sha256=sha(output / 'protocol.json'), configs=configs,
                method=method,task=task,seed=seed,
                states=[original._cpu(h.state_dict()) for h in heads],
                optimizers=[original._cpu(o.state_dict()) for o in optimizers],
                best=best,best_epochs=epochs,best_states=states,epoch=completed,budget=budget,
                history=history,extensions=extensions))
            write(dest / 'progress.json', dict(state='training', method=method, task=task, seed=seed,
                completed_epochs=completed,budget=budget,validation_ce=ce,best_validation_ce=best,
                elapsed_seconds=time.monotonic()-started,updated_unix=time.time()))
        winner = min(range(len(configs)), key=lambda i:(best[i],i))
        model = heads[winner]; model.load_state_dict(states[winner])
        logits = predict([model], val, vr, method, cfg, device, output)[0]
        probs = original._probabilities(logits)
        threshold = original.accuracy_threshold(targets(val,task)[vr],probs[:,1]) if task=='binary' else None
        frame = val['meta'].iloc[vr][['base_id','group_id','source','label','prompt_tokens']].copy()
        for c in range(logits.shape[1]): frame[f'logit_{c}']=logits[:,c]
        original._save_frame(dest/'validation_predictions.parquet',frame)
        head_metadata = model.metadata()
        original.atomic_save(dest/'selected_head.pt',dict(protocol_sha256=sha(output/'protocol.json'),
            state=states[winner],configuration=configs[winner],method=method,task=task,seed=seed,
            selector=selectors.get(configs[winner].get('l1')),head_metadata=head_metadata))
        artifacts={str((dest/n).resolve()):sha(dest/n) for n in ('selected_head.pt','validation_predictions.parquet')}
        saved=dict(complete=True,protocol_sha256=sha(output/'protocol.json'),method=method,task=task,seed=seed,
            configuration=configs[winner],candidate_configurations=configs,configuration_validation_ce=best,
            best_epoch=epochs[winner],training_rows=len(tr),validation_rows=len(vr),threshold=threshold,
            final_budget=budget,extensions=extensions,artifacts=artifacts,head_metadata=head_metadata,
            selection_scope='validation_only',formal_test_opened=False,history=history)
        write(dest/'selection.json',saved)
        if seed==42:
            publish_pilot_configuration(output,method,task,saved)
        write(dest/'progress.json',dict(state='selected',method=method,task=task,seed=seed,
            completed_epochs=completed,budget=budget,updated_unix=time.time()))
        return saved


def lock_selections(output):
    output=Path(output);p=protocol(output);artifacts={}
    for method in METHODS:
        for task in TASKS:
            for seed in SEEDS:
                dest=folder(output,method,task,seed)
                if not (dest/'selection.json').exists():return None
                selected=selection(output,method,task,seed)
                artifacts.update(selected['artifacts'])
                artifacts[str((dest/'selection.json').resolve())]=sha(dest/'selection.json')
            config_lock(output,method,task)
            path=output/'configurations'/f'{method}_{task}.json';artifacts[str(path.resolve())]=sha(path)
    if (output/'selection_lock.json').exists():return verify_test_lock(output)
    write(output/'selection_lock.json',dict(complete=True,protocol_sha256=sha(output/'protocol.json'),
        artifacts=artifacts,formal_heads=18,test_opened=False,locked_unix=time.time()))
    return verify_test_lock(output)


def evaluate(output,method,task,seed,device='cpu'):
    output=Path(output);verify_test_lock(output);p=protocol(output);dest=folder(output,method,task,seed)
    with pooling.locked(dest/'.job_lock',nonblocking=True):
        if (dest/'test_results.json').exists():return read(dest/'test_results.json')
        selected=selection(output,method,task,seed)
        saved=torch.load(dest/'selected_head.pt',map_location='cpu',weights_only=True)
        test=data(output,'test',method);indices=rows_for(test,task)
        model=make_head(method,test['hidden_size'],2 if task=='binary' else 5,seed,
                        saved['configuration'],p,saved['selector']).to(device)
        model.load_state_dict(saved['state'])
        logits=predict([model],test,indices,method,p['settings'],device,output)[0]
        probs=original._probabilities(logits);truth=targets(test,task)[indices]
        frame=test['meta'].iloc[indices][['base_id','group_id','source','label','prompt_tokens']].copy()
        for c in range(logits.shape[1]):frame[f'logit_{c}']=logits[:,c];frame[f'probability_{c}']=probs[:,c]
        if task=='binary':
            metrics=original.binary_metrics(truth,probs[:,1],selected['threshold'])
            fixed=original.binary_metrics(truth,probs[:,1],.5)
            metrics['macro_f1']=original.multiclass_metrics(truth,(probs[:,1]>=selected['threshold']).astype(int),range(2))['macro_f1']
        else:
            metrics=original.multiclass_metrics(truth+1,logits.argmax(-1)+1,range(1,6));fixed=None
        original._save_frame(dest/'test_predictions.parquet',frame)
        result=dict(complete=True,protocol_sha256=sha(output/'protocol.json'),
            selection_lock_sha256=sha(output/'selection_lock.json'),method=method,task=task,seed=seed,
            rows=len(indices),metrics=metrics,fixed_threshold_05=fixed,configuration=saved['configuration'],
            head_metadata=saved['head_metadata'],prediction_sha256=sha(dest/'test_predictions.parquet'))
        write(dest/'test_results.json',result)
        write(dest/'progress.json',dict(state='test_complete',method=method,task=task,seed=seed,updated_unix=time.time()))
        return result


def summarize(output):
    output=Path(output);p=protocol(output);rows=[];per_seed={};complete=True
    for method in METHODS:
        for task in TASKS:
            values=[]
            for seed in SEEDS:
                dest=folder(output,method,task,seed)/'test_results.json'
                if not dest.exists():complete=False;continue
                value=read(dest);values.append(value);per_seed[f'{method}/{task}/{seed}']=value
            if len(values)==3:
                metrics={}
                for name in ('accuracy','macro_f1','f1','auroc','fpr','recall','precision'):
                    if all(v['metrics'].get(name) is not None for v in values):
                        a=np.array([v['metrics'][name] for v in values]);metrics[name]=dict(mean=float(a.mean()),sample_std=float(a.std(ddof=1)),values=a.tolist())
                rows.append(dict(method=method,task=task,seeds=list(SEEDS),metrics=metrics))
    result=dict(schema=p['schema'],complete=complete,protocol_sha256=sha(output/'protocol.json'),
        formal_heads_completed=len(per_seed),formal_heads_total=18,aggregate=rows,per_seed=per_seed,
        provenance='Shared-backbone supervised method adaptations; not author released model capabilities')
    write(output/'results.json',result)
    return result
