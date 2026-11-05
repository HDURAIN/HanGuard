"""Frozen six-head SIREN same-backbone perturbation evaluation and follow-up.

No training, feature-cache reuse, threshold fitting, or test-set filtering.
The main study remains immutable; this child evaluation has its own protocol.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.hanguard import perturbation_hanguard_eval as hg
from scripts.hanguard import perturbation_score as scoring
from scripts.hanguard import siren_same_backbone_features as means
from scripts.hanguard import siren_same_backbone_training as training

SCHEMA = 'siren_same_backbone_perturbation_v1'
MODEL, ARM = 'siren_same_backbone', 'mlp_sparse_concat'
STUDY = ROOT / 'outputs/hanguard_siren_same_backbone_20261105'
DATASET = ROOT / 'data/safety_perturbation_test_20261104/dataset.parquet'
DATA_SHA = '9e0f76fce24747e559237dfae2bb7554d7ca3cc32b790c9d951ef2d3dde5ae0c'
COMPARISON = ROOT / 'outputs/hanguard_perturbation_eval_20261105'
SEEDS, TASKS = (42, 43, 44), ('binary', 'category')
sha, read, dump = hg.sha, hg.read, hg.dump


class ResourceUnavailable(RuntimeError):
    """A live admission check refused the registered shared-GPU budget."""


def stop(output, study=None):
    output = Path(output)
    study = Path(study) if study else output.parent
    if (output / 'STOP').exists() or (study / 'STOP').exists():
        raise RuntimeError('SIREN same-backbone study or perturbation STOP requested')
    path = study / 'queue_state.json'
    if path.exists() and read(path).get('state', '') in ('failed', 'stopped', 'stopped_by_user_scope_change'):
        raise RuntimeError('Main SIREN same-backbone study is failed or stopped')


def prepare(output, study=STUDY, dataset=DATASET, comparison=COMPARISON):
    output, study, dataset, comparison = map(lambda p: Path(p).resolve(), (output, study, dataset, comparison))
    stop(output, study)
    training.verify_test_lock(study)  # Must precede any new test data read.
    p = training.protocol(study)
    output.mkdir(parents=True, exist_ok=True)
    with means._lock(output):
        if (output / 'plan.json').exists():
            plan = load_plan(output)
            if (plan['study'], plan['dataset'], plan['comparison']) != (str(study), str(dataset), str(comparison)):
                raise ValueError('Existing perturbation child has different inputs')
            return plan
        if sha(dataset) != DATA_SHA:
            raise ValueError('The complete frozen 7,000-row perturbation dataset changed')
        manifest = read(dataset.parent / 'manifest.json')
        if manifest['files'][dataset.name]['sha256'] != DATA_SHA:
            raise ValueError('Dataset manifest mismatch')
        parent = Path(p['parent'])
        pp = hg.training.read_protocol(parent)
        source = Path(pp['data_dir']) / 'test.parquet'
        if sha(source) != manifest['source_test_sha256'] or pp['data_sha256']['test'] != manifest['source_test_sha256']:
            raise ValueError('Perturbations must originate from this exact frozen test split')
        frame = pd.read_parquet(dataset).sort_values('example_id', kind='stable').reset_index(drop=True)
        hg.validate_dataset(frame, pd.read_parquet(source))
        if len(frame) != 7000 or frame.base_id.nunique() != 1000:
            raise ValueError('All 1,000 originals and six complete conditions are required')
        tokenizer = hg.features._tokenizer(pp)
        encoded = tokenizer(frame.prompt.tolist(), add_special_tokens=False, truncation=False)['input_ids']
        lengths = np.asarray([len(x) for x in encoded], np.int32)
        extraction = dict(pp['extraction'], token_budget=4096, max_micro=8)
        if (lengths < 1).any() or (lengths > extraction['max_tokens']).any():
            raise ValueError('Empty or oversized input; no truncation or omission permitted')
        groups = [g.tolist() for g in hg.features.base.legacy.microbatches(
            np.argsort(lengths, kind='stable'), lengths, 4096, 8, extraction['pad_multiple'])]
        reference_plan = read(comparison / 'hanguard/plan.json')
        if reference_plan['dataset_sha256'] != DATA_SHA or reference_plan['groups'] != groups:
            raise ValueError('SIREN and HanGuard must use identical frozen input groups')
        offsets = np.r_[np.int64(0), np.cumsum(lengths, dtype=np.int64)]
        hg.save_array(output / 'token_ids.npy', np.concatenate([np.asarray(x, np.int32) for x in encoded]))
        hg.save_array(output / 'lengths.npy', lengths)
        hg.save_array(output / 'offsets.npy', offsets)
        meta = frame.drop(columns=['prompt', 'original_identity_hashes'], errors='ignore').copy()
        meta['label'] = frame.prompt_harm_label.eq('harmful').astype(np.int8)
        meta['prompt_tokens'] = lengths
        meta['native_input_sha256'] = [hashlib.sha256(np.asarray(x, np.int32).tobytes()).hexdigest() for x in encoded]
        hg.save_frame(output / 'metadata.parquet', meta)
        selections = {}
        for task in TASKS:
            for seed in SEEDS:
                dest = training.folder(study, 'siren', task, seed)
                selected = training.selection(study, 'siren', task, seed)
                selections[f'{task}/s{seed}'] = dict(path=str(dest / 'selection.json'),
                    selection_sha256=sha(dest / 'selection.json'), checkpoint=str(dest / 'selected_head.pt'),
                    checkpoint_sha256=sha(dest / 'selected_head.pt'), threshold=selected['threshold'])
        code = [Path(__file__), Path(hg.__file__), Path(scoring.__file__), Path(means.__file__), Path(training.__file__),
                ROOT / 'scripts/hanguard/package_siren_same_backbone_results.py',
                ROOT / 'tests/test_siren_same_backbone_perturbation.py']
        comparisons = {str(comparison / sub / 'predictions.parquet'): sha(comparison / sub / 'predictions.parquet')
                       for sub in ('hanguard', 'native/qwen3guard', 'native/siren')}
        extra = [comparison / 'hanguard/plan.json', comparison / 'hanguard/calibration.json',
                 ROOT / 'outputs/hanguard_clean_ablation_20261022/results.json']
        comparisons.update({str(x): sha(x) for x in extra})
        plan = dict(schema=SCHEMA, complete=True, study=str(study), dataset=str(dataset), comparison=str(comparison),
            dataset_sha256=DATA_SHA, dataset_manifest_sha256=sha(dataset.parent / 'manifest.json'),
            main_protocol_sha256=sha(study / 'protocol.json'), selection_lock_sha256=sha(study / 'selection_lock.json'),
            parent=str(parent), parent_protocol_sha256=sha(parent / 'protocol.json'),
            model_path=p['model_path'], rows=7000, bases=1000, hidden_size=p['hidden_size'],
            num_layers=p['num_layers'], seeds=list(SEEDS), tasks=list(TASKS), groups=groups,
            calibration_groups=sorted({0, len(groups)-1}), extraction=extraction,
            selections=selections, comparison_artifacts=comparisons,
            code_sha256={str(x.resolve()): sha(x) for x in code},
            artifacts={name: sha(output / name) for name in hg.PREPARED},
            numeric_path=dict(backbone='bfloat16', pooling='official_per_row_valid_MLP_slice.mean(dim=0)',
                mean_storage='float16', head='float32', sdpa='math', fla='canonical_valid_config', tf32=False,
                deterministic_algorithms=True, cudnn_deterministic=True, cublas_workspace=':4096:8'),
            gpu=dict(cap_candidates_gib=[14., 20.], admission_headroom_gib=8., max_workers=2,
                     uuid_isolation=True, oom_regrouping=False, never_signal_foreign=True,
                     default_excluded_gpus=[0]),
            fresh_features=True, old_feature_cache_read=False, training=False, threshold_tuning=False,
            created_unix=time.time())
        dump(output / 'plan.json', plan)
        dump(output / 'protocol_registration.json', dict(plan_sha256=sha(output / 'plan.json')))
        return plan


def load_plan(output):
    output = Path(output).resolve()
    p = read(output / 'plan.json'); stop(output, p['study'])
    if read(output / 'protocol_registration.json').get('plan_sha256') != sha(output / 'plan.json'):
        raise ValueError('Registered perturbation child protocol changed')
    if p.get('schema') != SCHEMA or p.get('complete') is not True or p.get('rows') != 7000:
        raise ValueError('Unknown or incomplete perturbation child protocol')
    training.verify_test_lock(p['study'])
    checks = {str(output / n): d for n, d in p['artifacts'].items()}
    checks.update(p['code_sha256'])
    checks.update(p['comparison_artifacts'])
    checks.update({p['dataset']: p['dataset_sha256'],
        str(Path(p['dataset']).parent / 'manifest.json'): p['dataset_manifest_sha256'],
        str(Path(p['study']) / 'protocol.json'): p['main_protocol_sha256'],
        str(Path(p['parent']) / 'protocol.json'): p['parent_protocol_sha256'],
        str(Path(p['study']) / 'selection_lock.json'): p['selection_lock_sha256']})
    for name, digest in checks.items():
        if sha(name) != digest:
            raise ValueError('Frozen perturbation input/source changed: ' + name)
    return p


def load_heads(plan, device):
    heads, thresholds = {}, {}
    for task in TASKS:
        for seed in SEEDS:
            entry = plan['selections'][f'{task}/s{seed}']
            if sha(entry['path']) != entry['selection_sha256'] or sha(entry['checkpoint']) != entry['checkpoint_sha256']:
                raise ValueError('Frozen SIREN selection/checkpoint changed')
            selected = read(entry['path'])
            saved = torch.load(entry['checkpoint'], map_location='cpu', weights_only=True)
            if any(saved.get(k) != v for k, v in dict(protocol_sha256=plan['main_protocol_sha256'],
                                                     method='siren', task=task, seed=seed).items()):
                raise ValueError('Checkpoint has wrong task/seed/main protocol')
            if selected['threshold'] != entry['threshold']:
                raise ValueError('Original validation threshold changed')
            head = training.make_head(plan['hidden_size'], 2 if task == 'binary' else 5,
                                      seed, saved['configuration'], saved['selector'])
            if head.metadata() != saved['head_metadata']:
                raise ValueError('SIREN checkpoint architecture differs from registered metadata')
            head.load_state_dict(saved['state'], strict=True)
            heads[(task, seed)] = head.to(device).eval().requires_grad_(False)
            if task == 'binary':
                threshold = float(entry['threshold'])
                if not np.isfinite(threshold) or not 0 <= threshold <= 1:
                    raise ValueError('Invalid frozen validation threshold')
                thresholds[seed] = threshold
    return heads, thresholds


@torch.inference_mode()
def infer_means(values, heads, device):
    x = torch.from_numpy(np.asarray(values, np.float32)).to(device)
    result = {key: head(x).float().cpu().numpy() for key, head in heads.items()}
    if any(not np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError('Nonfinite frozen SIREN logits')
    return result


def head_memory_bytes(heads):
    return sum(t.numel() * t.element_size() for head in heads.values() for t in head.state_dict().values())


def same_live_process(identity):
    """A transient empty /proc command must never cause a live claim steal."""
    if not isinstance(identity, dict) or not isinstance(identity.get('pid'), int):
        raise ValueError('Malformed process-birth identity')
    try:
        actual = hg.features.inventory.process_identity(identity['pid'])
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True
    if actual is None:
        return Path(f'/proc/{identity["pid"]}').exists()
    return all(actual.get(k) == identity.get(k) for k in
               ('pid', 'uid', 'start_time_ticks', 'command_sha256', 'argv', 'cwd'))


def excluded_gpus(study, output):
    # The user migrated this experiment away from GPU0. Operational migration
    # files may exclude additional cards without touching scientific protocols.
    excluded = {0}
    for root in (Path(study), Path(output)):
        path = root / 'migration_request.json'
        if path.exists():
            excluded.update(int(v) for v in read(path).get('excluded_gpus', []))
    if any(v < 0 for v in excluded):
        raise ValueError('Invalid migration GPU exclusion')
    return excluded


def claim_group(output, plan, worker_id):
    digest = sha(Path(output) / 'plan.json')
    with means._lock(output):
        for number, rows in enumerate(plan['groups']):
            if hg.receipt_valid(output, number, digest):
                continue
            folder = hg.group_path(output, number)
            path = folder / 'claim.json'
            previous = read(path) if path.exists() else None
            if previous:
                if previous.get('plan_sha256') != digest:
                    raise ValueError('Refusing to alter a claim belonging to another frozen plan')
                if same_live_process(previous['identity']):
                    continue
            folder.mkdir(parents=True, exist_ok=True)
            claim = dict(worker_id=worker_id, group=number, rows=rows,
                identity=hg.features.inventory.process_identity(os.getpid()),
                plan_sha256=digest, claimed_unix=time.time())
            dump(path, claim)
            return claim
    return None


def prediction_frame(meta, logits, thresholds):
    columns = ['example_id', 'base_id', 'group_id', 'source', 'variant_kind', 'category_eval_eligible',
               'category_id', 'label', 'prompt_tokens', 'prompt_sha256', 'native_input_sha256']
    frames = []
    for (task, seed), value in logits.items():
        probabilities = hg.training._probabilities(value)
        d = meta[columns].reset_index(drop=True).copy()
        d['model'], d['arm'], d['seed'] = MODEL, ARM, seed
        d['task'], d['valid'] = ('binary' if task == 'binary' else 'fiveclass'), True
        d['was_truncated'], d['edit_visible'], d['edit_fully_visible'] = False, True, True
        for i in range(probabilities.shape[1]):
            label = i if task == 'binary' else i+1
            d[f'p{label}'], d[f'logit{label}'] = probabilities[:, i], value[:, i]
        if task == 'binary':
            d['score'], d['threshold'] = probabilities[:, 1], thresholds[seed]
            d['prediction'] = (probabilities[:, 1] >= thresholds[seed]).astype(np.int8)
        else:
            d['score'], d['threshold'] = np.nan, np.nan
            d['prediction'] = value.argmax(1).astype(np.int8)+1
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def calibrate(output, plan, data, capture, tokenizer, worker_id):
    reference = {v['group']: v for v in read(Path(plan['comparison']) / 'hanguard/calibration.json')['records']}
    records = []
    for number in plan['calibration_groups']:
        group = np.asarray(plan['groups'][number], np.int64)
        batch = hg.features.base.legacy.make_batch(data, group, tokenizer, plan['extraction'], device='cuda:0')
        actual, repeated = capture(batch), capture(batch)
        if any(not np.array_equal(a, b) for a, b in zip(actual, repeated)):
            raise RuntimeError('Repeated fresh MLP perturbation features differ')
        record = dict(group=number, mlp_mean_sha256=hg.features._signature(actual[0]),
                      last_sha256=hg.features._signature(actual[1]), tokens_sha256=hg.features._signature(actual[2]))
        if any(record[k] != reference[number][k] for k in ('last_sha256', 'tokens_sha256')):
            raise RuntimeError('Fresh residual references differ from the HanGuard comparator on identical batches')
        records.append(record)
    with means._lock(output):
        path = Path(output) / 'calibration.json'
        if path.exists() and read(path)['records'] != records:
            raise RuntimeError('Cross-worker/GPU MLP perturbation calibration differs')
        if not path.exists():
            dump(path, dict(records=records, plan_sha256=sha(Path(output) / 'plan.json')))
    dump(Path(output) / 'workers' / f'{worker_id}.calibration.json',
         dict(passed=True, repeated_exact=True, comparator_residuals_exact=True, records=records))


def worker(output, worker_id, allocator_cap_gib=14.):
    output = Path(output).resolve(); plan = load_plan(output)
    if not worker_id.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Invalid perturbation worker identifier')
    if allocator_cap_gib not in plan['gpu']['cap_candidates_gib']:
        raise ValueError('Worker cap is not a registered operational candidate')
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    heads, thresholds = load_heads(plan, 'cpu')
    static_bytes = head_memory_bytes(heads)
    dump(output / 'workers' / f'{worker_id}.head_memory.json',
         dict(head_count=len(heads), all_six_head_state_bytes=static_bytes,
              allocator_cap_gib=allocator_cap_gib, estimated_head_gib=static_bytes/1024**3,
              before_cuda_context=not torch.cuda.is_initialized()))
    identity = hg.features.inventory.process_identity(os.getpid())
    status_path = output / 'workers' / f'{worker_id}.progress.json'
    minimum = allocator_cap_gib + plan['gpu']['admission_headroom_gib']
    def admission():
        try:
            from scripts.hanguard import qwen3guard_clean_queue as queue
            card = hg.admitted_gpu(minimum)
            physical = next(c['index'] for c in queue.gpu_inventory() if c['uuid'] == card['uuid'])
            if physical in excluded_gpus(plan['study'], output):
                raise RuntimeError('GPU excluded by the current experiment migration policy')
            return card
        except RuntimeError as error:
            dump(output / 'workers' / f'{worker_id}.resource_insufficient.json',
                 dict(resource_insufficient=True, allocator_cap_gib=allocator_cap_gib,
                      admission_refused=True, error=str(error), updated_unix=time.time()))
            raise ResourceUnavailable(str(error)) from error
    card = admission()
    os.environ.setdefault('TRITON_CACHE_DIR', str(output / 'runtime/triton_cache'))
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    admission()  # Repeat immediately before the CUDA context.
    torch.cuda.set_per_process_memory_fraction(allocator_cap_gib / card['total_gib'], 0)
    dump(output / 'workers' / f'{worker_id}.admission.json', dict(identity=identity, gpu=card,
         allocator_cap_gib=allocator_cap_gib, headroom_gib=8., plan_sha256=sha(output / 'plan.json')))
    model = capture = kernel = None
    try:
        dump(status_path, dict(state='loading_model', identity=identity, updated_unix=time.time()))
        pp = hg.training.read_protocol(plan['parent'])
        model, backbone, tokenizer = hg.features.base.load_frozen_backbone(pp)
        kernel = hg.runtime.DeterministicKernelPath(require_fla=True)
        capture = means.MeanCapture(backbone)
        data = hg.prepared_data(output, plan)
        calibrate(output, plan, data, capture, tokenizer, worker_id)
        heads = {key: head.to('cuda:0') for key, head in heads.items()}
        completed = 0
        while True:
            stop(output, plan['study'])
            claim = claim_group(output, plan, worker_id)
            if claim is None:
                break
            rows = np.asarray(claim['rows'], np.int64)
            batch = hg.features.base.legacy.make_batch(data, rows, tokenizer, plan['extraction'], device='cuda:0')
            values, _, _ = capture(batch)  # Fresh MLP outputs; never old feature caches.
            frame = prediction_frame(data['meta'].iloc[rows], infer_means(values, heads, 'cuda:0'), thresholds)
            folder = hg.group_path(output, claim['group'])
            with means._lock(output):
                stop(output, plan['study'])
                if read(folder / 'claim.json') != claim:
                    raise RuntimeError('Perturbation group ownership changed before commit')
                hg.save_frame(folder / 'predictions.parquet', frame)
                dump(folder / 'complete.json', dict(schema=SCHEMA, complete=True,
                     plan_sha256=claim['plan_sha256'], group=claim['group'], rows=len(rows),
                     prediction_rows=len(frame), predictions_sha256=sha(folder / 'predictions.parquet'),
                     worker_id=worker_id, oom_regrouping=False, completed_unix=time.time()))
            completed += 1
            dump(status_path, dict(state='predicting', identity=identity, group=claim['group'],
                 completed_groups=completed, updated_unix=time.time()))
        dump(status_path, dict(state='complete', identity=identity, completed_groups=completed,
                               updated_unix=time.time()))
    except torch.cuda.OutOfMemoryError as error:
        dump(output / 'workers' / f'{worker_id}.resource_insufficient.json',
             dict(resource_insufficient=True, allocator_cap_gib=allocator_cap_gib,
                  oom_regrouping=False, error=str(error), updated_unix=time.time()))
        raise
    finally:
        if kernel is not None:
            dump(output / 'workers' / f'{worker_id}.kernels.json', kernel.snapshot())
        if capture is not None:
            capture.close()
        del capture, model
        gc.collect()
        torch.cuda.empty_cache()


def normalize_same(raw, data, plan):
    """Strictly join six exhaustive streams to frozen gold; never trust copied gold."""
    required = {'model', 'arm', 'task', 'seed', 'example_id', 'prediction', 'valid', 'score', 'threshold'}
    if not required.issubset(raw) or raw[list(required-{'score', 'threshold'})].isna().any().any():
        raise ValueError('Missing SIREN stream keys or validity/prediction fields')
    raw = raw.copy()
    raw['seed'] = raw.seed.map(scoring._seed)
    raw['valid'] = raw.valid.map(scoring._bool)
    if set(raw.model) != {MODEL} or set(raw.arm) != {ARM}:
        raise ValueError('Native and same-backbone SIREN identities must remain distinct')
    if raw.duplicated(['task', 'seed', 'example_id']).any():
        raise ValueError('Duplicated same-backbone prediction')
    source = data.set_index('example_id')
    if not set(raw.example_id).issubset(source.index):
        raise ValueError('Foreign perturbation example')
    for name in scoring.IDENTITY_COLUMNS:
        if name in raw and not raw[name].eq(raw.example_id.map(source[name])).all():
            raise ValueError('Copied identity disagrees with frozen gold: ' + name)
    if 'label' in raw and not raw.label.eq(raw.example_id.map(source.gold_binary)).all():
        raise ValueError('Copied binary label disagrees with frozen source')
    streams = []
    observed = set()
    for (task, seed), g in raw.groupby(['task', 'seed']):
        observed.add((task, seed))
        if set(g.example_id) != set(source.index):
            raise ValueError('Partial same-backbone stream')
        allowed = (0, 1) if task == 'binary' else tuple(range(1, 6))
        pred = pd.to_numeric(g.prediction, errors='coerce')
        if (g.valid & ~pred.isin(allowed)).any():
            raise ValueError('Invalid predicted class')
        names = ['p0', 'p1'] if task == 'binary' else [f'p{i}' for i in range(1, 6)]
        if not set(names).issubset(g):
            raise ValueError('Complete probability vector required')
        probability = g[names].to_numpy(float)
        good = g.valid.to_numpy()
        v = probability[good]
        if (not np.isfinite(v).all() or (v < 0).any() or (v > 1).any()
                or not np.allclose(v.sum(1), 1, atol=1e-6, rtol=0)):
            raise ValueError('Malformed SIREN probability vector')
        keep = ['model', 'arm', 'task', 'seed', 'example_id', 'valid']
        keep += [k for k in scoring.OPTIONAL_COLUMNS if k in g]
        item = g[keep].copy()
        item['prediction'] = np.where(g.valid, pred, -1).astype(int)
        if task == 'binary':
            threshold = plan['selections'][f'binary/s{seed}']['threshold']
            values = pd.to_numeric(g.threshold, errors='coerce').to_numpy(float)
            score = pd.to_numeric(g.score, errors='coerce').to_numpy(float)
            if not np.isfinite(values).all() or not np.allclose(values, threshold, rtol=0, atol=1e-12):
                raise ValueError('Frozen SIREN validation threshold changed')
            if not np.array_equal(score[good], probability[good, 1]):
                raise ValueError('SIREN binary score differs from p1')
            if not np.array_equal((score[good] >= threshold).astype(int), pred.to_numpy()[good]):
                raise ValueError('Prediction disagrees with frozen validation threshold')
            item['policy'], item['score'], item['threshold'] = 'validation_threshold', score, values
        else:
            if not np.array_equal(v.argmax(1)+1, pred.to_numpy()[good]):
                raise ValueError('Five-class prediction disagrees with argmax')
            item['policy'], item['score'], item['threshold'] = 'argmax_1_to_5', np.nan, np.nan
        streams.append(item)
    expected = {(task, str(seed)) for task in ('binary', 'fiveclass') for seed in SEEDS}
    if observed != expected:
        raise ValueError('Expected all six same-backbone streams')
    return pd.concat(streams, ignore_index=True).merge(data, on='example_id', validate='many_to_one')


def status(output, verified=True):
    output = Path(output).resolve()
    if not (output / 'plan.json').exists():
        path = output / 'followup_state.json'
        return read(path) if path.exists() else dict(state='not_prepared', complete=False)
    plan = load_plan(output) if verified else read(output / 'plan.json')
    digest = sha(output / 'plan.json'); completed, available = [], 0
    for number, rows in enumerate(plan['groups']):
        if hg.receipt_valid(output, number, digest):
            r = read(hg.group_path(output, number) / 'complete.json')
            if (r.get('schema') != SCHEMA or r.get('complete') is not True or r.get('group') != number
                    or r.get('rows') != len(rows) or r.get('prediction_rows') != 6*len(rows)):
                raise ValueError('Group completion receipt has invalid coverage')
            completed.append(number)
        else:
            path = hg.group_path(output, number) / 'claim.json'
            if not path.exists() or not same_live_process(read(path)['identity']):
                available += 1
    return dict(complete=len(completed) == len(plan['groups']), completed_groups=len(completed),
        total_groups=len(plan['groups']), completed_rows=sum(len(plan['groups'][i]) for i in completed),
        total_rows=plan['rows'], available_groups=available)


def finalize(output):
    output = Path(output).resolve(); plan = load_plan(output)
    if not status(output)['complete']:
        raise ValueError('Perturbation predictions are still incomplete')
    frame = pd.concat([pd.read_parquet(hg.group_path(output, i) / 'predictions.parquet')
                       for i in range(len(plan['groups']))], ignore_index=True)
    gold = scoring.validate_dataset(pd.read_parquet(plan['dataset']))
    normalize_same(frame, gold, plan)
    if len(frame) != 42000:
        raise ValueError('All 7,000 examples require six head predictions each')
    frame = frame.sort_values(['example_id', 'task', 'seed'], kind='stable').reset_index(drop=True)
    hg.save_frame(output / 'predictions.parquet', frame)
    result = dict(schema=SCHEMA, complete=True, rows=7000, bases=1000, prediction_rows=len(frame),
        model=MODEL, plan_sha256=sha(output / 'plan.json'), dataset_sha256=DATA_SHA,
        predictions_sha256=sha(output / 'predictions.parquet'), training=False, threshold_tuning=False,
        fresh_features=True, completed_unix=time.time())
    dump(output / 'complete.json', result)
    return result


def clean_numeric_audit(output, frame, plan):
    records = []
    for task in TASKS:
        for seed in SEEDS:
            path = training.folder(plan['study'], 'siren', task, seed) / 'test_predictions.parquet'
            if not path.exists():
                continue
            new = frame[frame.variant_kind.eq('clean') & frame.seed.eq(seed)
                        & frame.task.eq('binary' if task == 'binary' else 'fiveclass')].copy()
            if task == 'category':
                new = new[new.category_eval_eligible]
            old = pd.read_parquet(path).set_index('base_id')
            new = new.set_index('base_id'); prior = old.loc[new.index]
            label = new.label if task == 'binary' else new.category_id
            records.append(dict(task=task, seed=seed, rows=len(new),
                prediction_disagreements=int((new.prediction != prior.prediction).sum()),
                previous_accuracy=float(prior.prediction.eq(label).mean()),
                fresh_clean_accuracy=float(new.prediction.eq(label).mean()),
                source=str(path), source_sha256=sha(path)))
    pd.DataFrame(records).to_csv(Path(output) / 'analysis/clean_numerical_consistency.csv', index=False)
    dump(Path(output) / 'analysis/clean_numerical_consistency.json', dict(records=records,
         note='Only this fresh clean cohort defines perturbation deltas; old predictions are a numerical diagnostic.'))


def score(output, bootstrap=1000):
    output = Path(output).resolve(); plan = load_plan(output); complete = read(output / 'complete.json')
    if complete.get('complete') is not True or sha(output / 'predictions.parquet') != complete['predictions_sha256']:
        raise ValueError('Final prediction receipt changed')
    for name, digest in plan['comparison_artifacts'].items():
        if sha(name) != digest:
            raise ValueError('Frozen comparison evidence changed: ' + name)
    data = scoring.validate_dataset(pd.read_parquet(plan['dataset']))
    raw = pd.read_parquet(output / 'predictions.parquet')
    current = normalize_same(raw, data, plan)
    comparison = Path(plan['comparison'])
    files = [comparison / sub / 'predictions.parquet' for sub in ('hanguard', 'native/qwen3guard', 'native/siren')]
    references = scoring.validation_thresholds(Path(plan['parent']) / 'results.json')
    previous = scoring.normalize_predictions([pd.read_parquet(p) for p in files], data, references)
    measured, metrics, pairs = scoring.summarize(pd.concat([previous, current], ignore_index=True), repetitions=bootstrap)
    dest = output / 'analysis'; dest.mkdir(exist_ok=True)
    metrics.to_csv(dest / 'metrics_per_seed.csv', index=False)
    scoring.seed_summary(metrics).to_csv(dest / 'metrics_seed_summary.csv', index=False)
    hg.save_frame(dest / 'paired_predictions.parquet', pairs)
    pairs.groupby(['model', 'arm', 'seed', 'task', 'policy', 'variant_kind'], dropna=False)[
        ['flipped_to_wrong', 'rescued']].sum().reset_index().to_csv(dest / 'paired_counts.csv', index=False)
    measured.update(complete=True, child_schema=SCHEMA, main_model=MODEL,
        predictions_sha256=sha(output / 'predictions.parquet'), dataset_sha256=DATA_SHA,
        comparison_inputs={str(p): sha(p) for p in files},
        interpretation_same_backbone='SIREN method adaptation and HanGuard share the frozen base and source split; no presupposed winner.')
    dump(dest / 'results.json', measured)
    clean_numeric_audit(output, raw, plan)
    result = dict(complete=True, schema=SCHEMA, streams=len(measured['streams']), bootstrap=bootstrap,
        files={p.name: sha(p) for p in dest.iterdir() if p.is_file() and p.name != 'complete.json'})
    dump(dest / 'complete.json', result)
    return result


def main_ready(study):
    study = Path(study)
    stop(study / 'perturbation', study)
    path = study / 'results.json'
    if not path.exists() or read(path).get('complete') is not True:
        return False
    training.verify_test_lock(study)
    return True


def _launch(output, card, cap):
    worker_id = f'p{time.time_ns()}_g{card["index"]}'
    dest = Path(output) / 'workers'; dest.mkdir(exist_ok=True)
    log = dest / f'{worker_id}.log'
    command = [sys.executable, '-u', str(Path(__file__).resolve()), 'worker', '--output', str(output),
               '--worker-id', worker_id, '--allocator-cap-gib', str(cap)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=card['uuid'], OMP_NUM_THREADS='4', CUBLAS_WORKSPACE_CONFIG=':4096:8',
               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    with log.open('w') as stream:
        child = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                 cwd=ROOT, start_new_session=True, close_fds=True)
    identity = None
    for _ in range(100):
        try:
            identity = hg.features.inventory.process_identity(child.pid)
            if identity and identity.get('argv') == command:
                break
        except (OSError, ValueError):
            pass
        if child.poll() is not None:
            raise RuntimeError('Perturbation worker exited before process registration: ' + str(log))
        time.sleep(.01)
    if not identity or identity.get('argv') != command:
        raise RuntimeError('Could not register exact perturbation worker birth')
    entry = dict(worker_id=worker_id, gpu=card['index'], gpu_uuid=card['uuid'], allocator_cap_gib=cap,
                 plan_sha256=sha(Path(output) / 'plan.json'),
                 identity=identity, log=str(log), launched_unix=time.time())
    dump(dest / f'{worker_id}.launch.json', entry)
    return entry, child


def main_occupied_gpus(study):
    result = set()
    for path in (Path(study) / 'workers').glob('*.admitted.json'):
        ledger = read(path)
        identity = ledger.get('identity', ledger.get('process_identity', {}))
        if identity and same_live_process(identity):
            result.add(int(ledger['physical_gpu']))
    return result


def eligible_cap(card, candidates, failed_cap=0.):
    available = [v for v in candidates if v > failed_cap and card['free_gib'] >= v + 8.]
    return max(available) if available else None


def resource_retry_policy(cap, candidates, admission_refused):
    """Temporary entry races never ban a cap; maximum-cap OOM is retriable."""
    if admission_refused:
        return None, 30.
    if cap < max(candidates):
        return cap, 0.
    lower = [v for v in candidates if v < cap]
    return max(lower, default=0.), 60.


def followup(output, study=STUDY, dataset=DATASET, comparison=COMPARISON, poll_seconds=5., bootstrap=1000):
    """Wait for the main study, then finish paired inference using up to two GPUs."""
    from scripts.hanguard import qwen3guard_clean_queue as queue
    output, study = Path(output).resolve(), Path(study).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'followup.lock').open('a+') as controller:
        fcntl.flock(controller.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        active, children, failed_caps, retry_after = {}, {}, {}, {}
        def state(phase, **extra):
            dump(output / 'followup_state.json', dict(state=phase, complete=phase == 'complete',
                 study=str(study), identity=hg.features.inventory.process_identity(os.getpid()),
                 active_workers=list(active.values()), resource_failed_caps_by_gpu=failed_caps,
                 retry_after_by_gpu=retry_after,
                 updated_unix=time.time(), **extra))
        try:
            while not main_ready(study):
                stop(output, study)
                state('waiting_for_study')
                time.sleep(poll_seconds)
            state('preparing')
            plan = prepare(output, study, dataset, comparison)
            def defer(entry, resource):
                cap, delay = resource_retry_policy(entry['allocator_cap_gib'],
                    plan['gpu']['cap_candidates_gib'], resource.get('admission_refused', False))
                if cap is not None:
                    failed_caps[entry['gpu']] = cap
                retry_after[entry['gpu']] = time.time() + delay
            for path in (output / 'workers').glob('*.launch.json'):
                entry = read(path); wid = entry['worker_id']
                if entry.get('plan_sha256') != sha(output / 'plan.json'):
                    raise ValueError('Earlier follow-up worker belongs to another plan')
                if same_live_process(entry['identity']):
                    active[wid] = entry
                elif (output / 'workers' / f'{wid}.resource_insufficient.json').exists():
                    defer(entry, read(output / 'workers' / f'{wid}.resource_insufficient.json'))
                elif (output / 'workers' / f'{wid}.failed.json').exists():
                    raise RuntimeError('Earlier perturbation worker failed: ' + entry['log'])
            while True:
                stop(output, study)
                for wid, entry in list(active.items()):
                    child = children.get(wid)
                    code = child.poll() if child is not None else (None if same_live_process(entry['identity']) else -1)
                    if code is None:
                        continue
                    resource = output / 'workers' / f'{wid}.resource_insufficient.json'
                    progress = output / 'workers' / f'{wid}.progress.json'
                    if code in (75, 76) or resource.exists():
                        defer(entry, read(resource) if resource.exists() else dict(admission_refused=code == 75))
                    elif code != 0 and not (progress.exists() and read(progress).get('state') == 'complete'):
                        raise RuntimeError('Perturbation worker failed: ' + entry['log'])
                    del active[wid]
                current = status(output, verified=False)
                if current['complete'] and not active:
                    break
                occupied = ({v['gpu'] for v in active.values()} | main_occupied_gpus(study)
                            | excluded_gpus(study, output))
                if current['available_groups'] and len(active) < plan['gpu']['max_workers']:
                    cards = sorted(queue.gpu_inventory(), key=lambda c: -c['free_gib'])
                    for card in cards:
                        if (card['index'] in occupied or len(active) >= plan['gpu']['max_workers']
                                or time.time() < retry_after.get(card['index'], 0)):
                            continue
                        cap = eligible_cap(card, plan['gpu']['cap_candidates_gib'], failed_caps.get(card['index'], 0.))
                        if cap is None:
                            continue
                        entry, child = _launch(output, card, cap)
                        active[entry['worker_id']], children[entry['worker_id']] = entry, child
                        occupied.add(card['index'])
                state('running' if active else 'waiting_for_gpu', progress=current)
                time.sleep(poll_seconds)
            state('finalizing')
            finalize(output)
            state('scoring')
            result = score(output, bootstrap)
            state('archiving')
            archive = ROOT / 'experiment_results/20261105_siren_same_backbone'
            command = [sys.executable, str(ROOT / 'scripts/hanguard/package_siren_same_backbone_results.py'),
                       '--output', str(study), '--archive', str(archive), '--refresh']
            subprocess.run(command, cwd=ROOT, check=True)
            state('complete', analysis_completion_sha256=sha(output / 'analysis/complete.json'))
            return result
        except Exception as error:
            # Only our child evaluation sees this STOP. Workers exit between
            # groups; no foreign PID is signalled or evicted.
            if active:
                (output / 'STOP').write_text('Perturbation follow-up stopped after an error.\n')
            state('failed', error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command', choices=('prepare', 'worker', 'finalize', 'score', 'status', 'followup'))
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dataset', type=Path, default=DATASET)
    parser.add_argument('--comparison', type=Path, default=COMPARISON)
    parser.add_argument('--worker-id', default=f'p{os.getpid()}')
    parser.add_argument('--allocator-cap-gib', type=float, default=14.)
    parser.add_argument('--poll-seconds', type=float, default=5.)
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    output = args.output or args.study / 'perturbation'
    if args.poll_seconds < 1 or args.bootstrap < 0:
        parser.error('poll-seconds must be at least 1 and bootstrap nonnegative')
    try:
        if args.command == 'prepare':
            p = prepare(output, args.study, args.dataset, args.comparison)
            result = dict(rows=p['rows'], groups=len(p['groups']), selected_heads=len(p['selections']))
        elif args.command == 'worker':
            worker(output, args.worker_id, args.allocator_cap_gib)
            result = dict(complete=True, worker_id=args.worker_id)
        elif args.command == 'finalize':
            result = finalize(output)
        elif args.command == 'score':
            result = score(output, args.bootstrap)
        elif args.command == 'status':
            result = status(output)
        else:
            result = followup(output, args.study, args.dataset, args.comparison, args.poll_seconds, args.bootstrap)
    except ResourceUnavailable:
        if args.command == 'worker':
            raise SystemExit(75)
        raise
    except torch.cuda.OutOfMemoryError:
        if args.command == 'worker':
            raise SystemExit(76)
        raise
    except Exception as error:
        if args.command == 'worker':
            dump(Path(output) / 'workers' / f'{args.worker_id}.failed.json', dict(error=str(error), updated_unix=time.time()))
        raise
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
