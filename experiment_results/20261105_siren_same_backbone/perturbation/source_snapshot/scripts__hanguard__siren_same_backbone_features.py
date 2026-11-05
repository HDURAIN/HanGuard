"""Hash-bound MLP-output mean features for the same-backbone SIREN comparison.

Reuse the completed parent's token IDs, row order, original microbatches and
deterministic model path. Only per-block MLP-output valid-token means are newly stored.
Partial attempts are never reused; only receipt-verified chunks are resumable.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.hanguard import clean_ablation_features as clean
from scripts.hanguard import clean_ablation_runtime as runtime

SCHEMA = 'hanguard_siren_same_backbone_mlp_mean_v1'
SPLITS = ('train', 'validation', 'test')
PAYLOADS = ('mean.npy', 'rows.npy', 'row_identity.json')
_HASHES = {}
_TEST_LOCKS = {}
read, dump = clean.read, clean.dump


def sha(path):
    """Rehash a file whenever its filesystem identity or contents can change."""
    path = Path(path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in _HASHES:
        _HASHES[key] = clean.sha(path)
    return _HASHES[key]


def _protocol(output):
    # Avoid a runner/features import cycle and never bypass runner verification.
    from scripts.hanguard import siren_same_backbone_study
    result = siren_same_backbone_study.verify(Path(output))
    return result if isinstance(result, dict) else read(Path(output) / 'protocol.json')


def _verify_test_lock(output):
    from scripts.hanguard.siren_same_backbone_training import verify_test_lock
    return verify_test_lock(output)


def _barrier(output, split):
    if split not in SPLITS:
        raise ValueError(f'Unknown split: {split}')
    output = Path(output).resolve()
    clean.base.check_stop(output)
    if split == 'test':
        lock_path = output / 'selection_lock.json'
        if not lock_path.exists():
            raise ValueError('Test mean features require the completed selection lock')
        lock = read(lock_path)
        if lock.get('complete') is not True or lock.get('protocol_sha256') != sha(output / 'protocol.json'):
            raise ValueError('Test selection lock is incomplete or bound to another protocol')
        if not isinstance(lock.get('artifacts'), dict):
            raise ValueError('Test selection lock must bind all selected artifacts')
        identities = []
        for name in sorted(lock['artifacts']):
            path = _inside(name, output)
            stat = path.stat()
            identities.append((str(path), stat.st_dev, stat.st_ino, stat.st_size,
                               stat.st_mtime_ns, stat.st_ctime_ns))
        identity = (sha(lock_path), sha(output / 'protocol.json'), tuple(identities))
        if _TEST_LOCKS.get(str(output)) != identity:
            # The shared validator checks all six real selections and two
            # configuration locks. A complete=True stub cannot open test data.
            _verify_test_lock(output)
            _TEST_LOCKS[str(output)] = identity


def _inside(path, output):
    path, output = Path(path).resolve(), Path(output).resolve()
    if not path.is_relative_to(output):
        raise ValueError('Mean feature artifact escaped this study')
    return path


def _folder(output, split):
    return _inside(Path(output) / 'mean_features' / split, output)


@contextmanager
def _lock(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'claims.lock').open('a+') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _parent_data(output, split, protocol):
    parent = Path(protocol['parent']).resolve()
    pp = clean._protocol(parent)
    if (Path(protocol['model_path']).resolve() != Path(pp['model_path']).resolve()
            or protocol['num_layers'] != pp['num_layers'] or protocol['hidden_size'] != pp['hidden_size']
            or protocol['data_sha256'] != pp['data_sha256']):
        raise ValueError('Mean extraction does not match the registered parent model/data')
    extraction = pp['extraction']
    expected = (extraction['token_budget'], extraction['max_micro'], extraction['pad_multiple'])
    actual = (protocol.get('feature_batch_token_budget', expected[0]),
              protocol.get('feature_max_micro', protocol.get('max_micro', expected[1])),
              protocol.get('feature_pad_multiple', protocol.get('pad_multiple', expected[2])))
    if actual != expected:
        raise ValueError('Mean features must preserve the complete parent microbatch shapes')
    plan, data = clean._prepared(parent, split)
    return parent, pp, plan, data


def _identity(output, split, protocol, parent, plan):
    source = clean._folder(parent, split)
    return dict(schema=SCHEMA, complete=True, split=split,
        protocol_sha256=sha(Path(output) / 'protocol.json'), parent=str(parent),
        parent_protocol_sha256=sha(parent / 'protocol.json'),
        parent_plan_sha256=sha(source / 'plan.json'),
        parent_manifest_sha256=sha(source / 'manifest.json'),
        rows=plan['rows'], num_layers=protocol['num_layers'], hidden_size=protocol['hidden_size'],
        dtype='float16', pooling='mlp_output_valid_token_mean',
        mean_operation='per_row_valid_slice.mean(dim=0)',
        mean_input_output_dtype='bfloat16', explicit_float32_promotion=False,
        normalization=None, reference='all_block_last_and_final_block_full_tokens_exact',
        ordered_base_id_sha256=plan['ordered_base_id_sha256'],
        groups=plan['groups'], chunks=plan['chunks'], extraction=plan['extraction'],
        test_selection_lock_sha256=sha(Path(output) / 'selection_lock.json') if split == 'test' else None)


def prepare(output, split):
    """Bind existing parent tokenization without reading or retokenizing text."""
    output = Path(output).resolve()
    _barrier(output, split)
    protocol = _protocol(output)
    parent, pp, plan, data = _parent_data(output, split, protocol)
    expected = _identity(output, split, protocol, parent, plan)
    folder = _folder(output, split)
    with _lock(folder):
        path = folder / 'plan.json'
        if path.exists():
            if read(path) != expected:
                raise ValueError('Registered mean feature preparation changed')
        else:
            dump(path, expected)
    return expected


def _prepared(output, split):
    _barrier(output, split)
    protocol = _protocol(output)
    parent, pp, parent_plan, data = _parent_data(output, split, protocol)
    path = _folder(output, split) / 'plan.json'
    plan = read(path)
    if plan != _identity(output, split, protocol, parent, parent_plan):
        raise ValueError('Mean feature plan or its parent bytes changed')
    return protocol, parent, parent_plan, plan, data


def _slice_mean(hidden, lengths):
    if hidden.ndim != 3 or len(lengths) != len(hidden) or not all(0 < v <= hidden.shape[1] for v in lengths):
        raise ValueError('MLP mean valid lengths changed')
    return torch.stack([hidden[row, :length].mean(dim=0) for row, length in enumerate(lengths)])


def masked_mean(hidden, mask):
    if hidden.ndim != 3 or mask.shape != hidden.shape[:2] or not mask.any(1).all():
        raise ValueError('Masked mean needs nonempty valid-token rows')
    if not torch.equal(mask.bool(), torch.arange(mask.shape[1], device=mask.device)[None]
                       < mask.sum(1)[:, None]):
        raise ValueError('MLP means require right-padding without internal mask holes')
    # Match CSSLab/SIREN utils/model_hooks.py: slice each row to valid length,
    # call mean in the activation dtype, then convert. No explicit FP32 mean.
    result = _slice_mean(hidden, mask.sum(1).tolist())
    if not torch.isfinite(result).all():
        raise ValueError('Nonfinite valid-token MLP mean')
    return result


class MeanCapture:
    """Pool each layer.mlp output; retain exact parent residual references."""
    def __init__(self, backbone):
        self.backbone, self.mask, self.means, self.lengths = backbone, None, {}, None
        self.count = len(backbone.layers)
        if any(not isinstance(getattr(layer, 'mlp', None), torch.nn.Module)
               for layer in backbone.layers):
            raise ValueError('Every decoder layer must expose its complete mlp module')
        self.reference = clean.JointCapture(backbone)
        self.handles = [layer.mlp.register_forward_hook(self._hook(i))
                        for i, layer in enumerate(backbone.layers)]

    def _hook(self, layer):
        def hook(module, inputs, output):
            if self.mask is None:
                return
            value = output[0] if isinstance(output, tuple) else output
            if value.is_cuda and value.dtype != torch.bfloat16:
                raise ValueError('Registered official pooling requires BF16 MLP activations')
            if layer in self.means:
                raise ValueError('An MLP module fired more than once during one forward')
            # Host lengths are fixed once per forward, avoiding a CUDA sync for
            # every row/layer without changing any mean reduction operation.
            self.means[layer] = _slice_mean(value, self.lengths).to(torch.float16)
        return hook

    @torch.inference_mode()
    def __call__(self, batch):
        mask = batch['attention_mask'].bool()
        if mask.ndim != 2 or not mask.any(1).all():
            raise ValueError('Every mean feature row needs a valid token')
        if not torch.equal(mask, torch.arange(mask.shape[1], device=mask.device)[None] < mask.sum(1)[:, None]):
            raise ValueError('Mean extraction requires the parent right-padding shape')
        self.mask = mask
        self.lengths = mask.sum(1).tolist()
        try:
            last, tokens = self.reference(batch)
            expected = set(range(self.count))
            if set(self.means) != expected:
                raise ValueError('Mean capture omitted an MLP module')
            mean = torch.stack([self.means[i] for i in range(self.count)], dim=1)
            if not torch.isfinite(mean).all():
                raise ValueError('Nonfinite MLP mean')
            return mean.cpu().numpy(), last, tokens
        finally:
            self.mask = None
            self.lengths = None
            self.means.clear()

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.reference.close()


def _chunk(output, split, number):
    return _folder(output, split) / 'chunks' / f'{int(number):06d}'


def _rows(plan, chunk):
    return np.concatenate([np.asarray(g, np.int64)
                           for g in plan['groups'][chunk['group_start']:chunk['group_stop']]])


def _receipt(output, split, plan, chunk):
    path = _chunk(output, split, chunk['chunk_id']) / 'receipt.json'
    if not path.exists():
        return None
    value = read(path)
    if (value.get('schema') != SCHEMA or value.get('complete') is not True
            or value.get('protocol_sha256') != plan['protocol_sha256']
            or value.get('plan_sha256') != sha(_folder(output, split) / 'plan.json')
            or value.get('chunk') != chunk or value.get('split') != split
            or set(value.get('artifacts', {})) != set(PAYLOADS)):
        raise ValueError('Committed mean receipt changed')
    target = _chunk(output, split, chunk['chunk_id']) / f'attempt_{value["attempt"]:03d}'
    for name, record in value['artifacts'].items():
        artifact = _inside(record['path'], target)
        if artifact.name != name or sha(artifact) != record['sha256']:
            raise ValueError(f'Committed mean feature bytes changed: {name}')
    array = np.load(value['artifacts']['mean.npy']['path'], mmap_mode='r', allow_pickle=False)
    rows = np.load(value['artifacts']['rows.npy']['path'], mmap_mode='r', allow_pickle=False)
    if (array.shape != (chunk['rows'], plan['num_layers'], plan['hidden_size'])
            or array.dtype != np.float16 or not np.array_equal(rows, _rows(plan, chunk))):
        raise ValueError('Committed mean shape or row coverage changed')
    return value


def _claim(output, split, plan, worker):
    if not re.fullmatch('[A-Za-z0-9_-]+', worker):
        raise ValueError('Invalid worker identifier')
    with _lock(_folder(output, split)):
        for chunk in plan['chunks']:
            if _receipt(output, split, plan, chunk):
                continue
            folder = _chunk(output, split, chunk['chunk_id'])
            path = folder / 'claim.json'
            previous = read(path) if path.exists() else None
            if previous:
                if (previous.get('study') != str(Path(output).resolve())
                        or previous.get('protocol_sha256') != plan['protocol_sha256']):
                    raise ValueError('Refusing to alter a claim belonging to another study')
                if not previous.get('released') and clean._same_live_process(previous['identity']):
                    continue
                if not previous.get('released'):
                    dump(folder / f'abandoned_attempt_{previous["attempt"]:03d}.json', previous)
            attempt = 1 if previous is None else previous['attempt'] + 1
            target = folder / f'attempt_{attempt:03d}'
            target.mkdir(parents=True, exist_ok=False)
            value = dict(study=str(Path(output).resolve()), protocol_sha256=plan['protocol_sha256'],
                worker_id=worker, identity=clean.inventory.process_identity(os.getpid()),
                chunk=chunk, attempt=attempt, directory=str(target.resolve()), created_unix=time.time())
            dump(path, value)
            return value
    return None


def _parent_chunk(parent, split, parent_plan, data, chunk):
    """Verify and mmap only this chunk, avoiding rereading all parent tokens."""
    manifest = read(clean._folder(parent, split) / 'manifest.json')
    entry = next(v for v in manifest['chunks'] if v['chunk_id'] == chunk['chunk_id'])
    receipt_path = clean._chunk(parent, split, chunk['chunk_id']) / 'receipt.json'
    if sha(receipt_path) != entry['receipt_sha256']:
        raise ValueError('Parent feature receipt bytes changed')
    receipt = clean._receipt(parent, split, parent_plan, chunk)
    if receipt is None or receipt['artifacts'] != entry['artifacts']:
        raise ValueError('Parent chunk is incomplete or changed')
    target = clean._chunk(parent, split, chunk['chunk_id']) / f'attempt_{receipt["attempt"]:03d}'
    arrays = {}
    for name, value in receipt['artifacts'].items():
        path = clean._within(value['path'], target)
        if sha(path) != value['sha256']:
            raise ValueError(f'Parent cached feature bytes changed: {name}')
        if name.endswith('.npy'):
            arrays[name] = np.load(path, mmap_mode='r', allow_pickle=False)
    expected_rows = _rows(parent_plan, chunk)
    identity = read(receipt['artifacts']['row_identity.json']['path'])
    if (not np.array_equal(arrays['rows.npy'], expected_rows)
            or not np.array_equal(arrays['lengths.npy'], data['lengths'][expected_rows])
            or identity['base_ids'] != data['meta'].base_id.iloc[expected_rows].tolist()
            or arrays['last.npy'].shape != (len(expected_rows), parent_plan['num_layers'], parent_plan['hidden_size'])
            or not np.array_equal(np.diff(arrays['offsets.npy']), arrays['lengths.npy'])
            or not np.array_equal(arrays['last.npy'][:, -1], arrays['tokens.npy'][arrays['offsets.npy'][1:] - 1])):
        raise ValueError('Parent mean-reference row identity or final tokens changed')
    arrays['where'] = {int(row): i for i, row in enumerate(expected_rows)}
    return arrays


def _difference(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError('Reference comparison shape changed')
    diff = actual.astype(np.float64) - expected.astype(np.float64)
    rms = float(np.sqrt(np.mean(diff * diff)))
    scale = float(np.sqrt(np.mean(expected.astype(np.float64) ** 2)))
    return dict(exact=bool(np.array_equal(actual, expected)), max_abs=float(np.max(np.abs(diff))),
                rms=rms, relative_rms=rms / max(scale, 1e-30))


def _compare_reference(last, tokens, reference, rows):
    positions = np.asarray([reference['where'][int(row)] for row in rows], np.int64)
    old_last = np.asarray(reference['last.npy'][positions])
    old_tokens = np.concatenate([reference['tokens.npy'][reference['offsets.npy'][position]:
                                   reference['offsets.npy'][position + 1]] for position in positions])
    return dict(last=_difference(last, old_last), final_tokens=_difference(tokens, old_tokens))


def _extract_chunk(output, split, worker, claim, plan, data, parent, parent_plan, capture, tokenizer, device):
    target, chunk = Path(claim['directory']), claim['chunk']
    if any(target.iterdir()):
        raise ValueError('Uncommitted mean attempts must not be reused')
    reference = _parent_chunk(parent, split, parent_plan, data, chunk)
    rows = _rows(plan, chunk)
    mean = np.lib.format.open_memmap(target / 'mean.partial.npy', mode='w+', dtype=np.float16,
        shape=(len(rows), plan['num_layers'], plan['hidden_size']))
    checks, offset = [], 0
    for number in range(chunk['group_start'], chunk['group_stop']):
        _barrier(output, split)
        group = np.asarray(plan['groups'][number], np.int64)
        batch = clean.base.legacy.make_batch(data, group, tokenizer, plan['extraction'], device=device)
        current, last, tokens = capture(batch)
        check = dict(group=number, **_compare_reference(last, tokens, reference, group))
        checks.append(check)
        if not check['last']['exact'] or not check['final_tokens']['exact']:
            dump(target / 'reference_mismatch.json', dict(passed=False, checks=checks))
            raise RuntimeError('Re-extracted features differ from the parent; inspect reference_mismatch.json')
        mean[offset:offset + len(group)] = current
        offset += len(group)
        dump(_folder(output, split) / 'workers' / f'{worker}.progress.json',
            dict(split=split, chunk_id=chunk['chunk_id'], completed_rows=offset,
                 chunk_rows=len(rows), completed_groups=number - chunk['group_start'] + 1, updated_unix=time.time()))
    if offset != len(rows):
        raise ValueError('Mean extraction omitted rows')
    mean.flush()
    del mean
    (target / 'mean.partial.npy').replace(target / 'mean.npy')
    clean._save_array(target / 'rows.npy', rows)
    dump(target / 'row_identity.json', dict(base_ids=data['meta'].base_id.iloc[rows].tolist(),
        mlp_output_valid_token_mean=True, mean_input_output_dtype='bfloat16',
        mean_operation='per_row_valid_slice.mean(dim=0)', checks=checks))
    receipt = dict(schema=SCHEMA, complete=True, split=split, protocol_sha256=plan['protocol_sha256'],
        plan_sha256=sha(_folder(output, split) / 'plan.json'), chunk=chunk, attempt=claim['attempt'],
        worker_id=worker, parent_last_exact=True, parent_final_tokens_exact=True,
        artifacts={n: dict(path=str((target / n).resolve()), sha256=sha(target / n)) for n in PAYLOADS})
    with _lock(_folder(output, split)):
        if read(_chunk(output, split, chunk['chunk_id']) / 'claim.json') != claim:
            raise ValueError('Mean feature claim changed before publication')
        _barrier(output, split)
        dump(_chunk(output, split, chunk['chunk_id']) / 'receipt.json', receipt)
    return receipt


def _finalize(output, split, plan):
    folder = _folder(output, split)
    with _lock(folder):
        records = [_receipt(output, split, plan, c) for c in plan['chunks']]
        if any(r is None for r in records):
            return False
        destination, manifest_path = folder / 'mean.npy', folder / 'manifest.json'
        shape = (plan['rows'], plan['num_layers'], plan['hidden_size'])
        if not destination.exists():
            partial = folder / f'mean.{os.getpid()}.{time.time_ns()}.partial.npy'
            values = np.lib.format.open_memmap(partial, mode='w+', dtype=np.float16, shape=shape)
        else:
            partial = None
            values = np.load(destination, mmap_mode='r', allow_pickle=False)
            if values.shape != shape or values.dtype != np.float16:
                raise ValueError('Canonical mean feature shape changed')
        seen = np.zeros(plan['rows'], bool)
        for record in records:
            rows = np.load(record['artifacts']['rows.npy']['path'], mmap_mode='r', allow_pickle=False)
            source = np.load(record['artifacts']['mean.npy']['path'], mmap_mode='r', allow_pickle=False)
            if seen[rows].any() or not np.isfinite(source).all():
                raise ValueError('Mean chunks overlap or contain nonfinite values')
            if partial is not None:
                values[rows] = source
            elif not np.array_equal(values[rows], source):
                raise ValueError('Published canonical mean differs from immutable chunks')
            seen[rows] = True
        if not seen.all():
            raise ValueError('Mean chunks omitted rows')
        if partial is not None:
            values.flush()
            del values
            partial.replace(destination)
        result = dict(schema=SCHEMA, complete=True, split=split, protocol_sha256=plan['protocol_sha256'],
            plan_sha256=sha(folder / 'plan.json'), shape=list(shape), dtype='float16',
            mean_sha256=sha(destination), ordered_base_id_sha256=plan['ordered_base_id_sha256'],
            chunks=[dict(chunk_id=c['chunk_id'], receipt_sha256=sha(_chunk(output, split, c['chunk_id']) / 'receipt.json'))
                    for c in plan['chunks']])
        if manifest_path.exists() and read(manifest_path) != result:
            raise ValueError('Published mean manifest changed')
        if not manifest_path.exists():
            dump(manifest_path, result)
    return True


def is_complete(output, split):
    _barrier(output, split)
    folder = _folder(output, split)
    if not (folder / 'plan.json').exists() or not (folder / 'manifest.json').exists():
        return False
    load_mean(output, split)
    return True


def load_mean(output, split):
    """Return a read-only canonical mmap in the parent's metadata row order."""
    protocol, parent, parent_plan, plan, data = _prepared(output, split)
    folder = _folder(output, split)
    manifest = read(folder / 'manifest.json')
    expected = dict(schema=SCHEMA, complete=True, split=split, protocol_sha256=plan['protocol_sha256'],
        plan_sha256=sha(folder / 'plan.json'), shape=[plan['rows'], plan['num_layers'], plan['hidden_size']],
        dtype='float16', mean_sha256=sha(folder / 'mean.npy'),
        ordered_base_id_sha256=plan['ordered_base_id_sha256'],
        chunks=[dict(chunk_id=c['chunk_id'], receipt_sha256=sha(_chunk(output, split, c['chunk_id']) / 'receipt.json'))
                for c in plan['chunks']])
    if manifest != expected:
        raise ValueError('Canonical mean manifest or array bytes changed')
    for chunk in plan['chunks']:
        if _receipt(output, split, plan, chunk) is None:
            raise ValueError('Canonical means depend on an incomplete chunk')
    value = np.load(folder / 'mean.npy', mmap_mode='r', allow_pickle=False)
    if value.shape != tuple(expected['shape']) or value.dtype != np.float16:
        raise ValueError('Canonical mean array shape/dtype changed')
    return value


def _admit(output, worker_id, device):
    """Verify the study runner's exact worker birth and UUID-isolated GPU."""
    if not re.fullmatch('[A-Za-z0-9_-]+', worker_id) or not str(device).startswith('cuda'):
        raise ValueError('A registered GPU feature worker is required')
    ledger = read(Path(output) / 'workers' / f'{worker_id}.admitted.json')
    actual = clean.inventory.process_identity(os.getpid())
    expected = ledger.get('identity', ledger.get('process_identity', {}))
    keys = ('pid', 'uid', 'start_time_ticks', 'command_sha256', 'argv', 'cwd')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if (any(expected.get(k) != actual.get(k) for k in keys)
            or ledger.get('protocol_sha256') != sha(Path(output) / 'protocol.json')
            or not visible.startswith('GPU-') or visible != ledger.get('gpu_uuid')):
        raise ValueError('GPU admission does not bind this exact worker birth and UUID')
    torch.cuda.init()
    if torch.cuda.device_count() != 1:
        raise ValueError('Exactly one UUID-isolated GPU is required')


def _calibration(output, split, worker, plan, data, parent, parent_plan, capture, tokenizer, device):
    """Prove the most memory-intensive original groups fit without regrouping."""
    costs = []
    for number, group in enumerate(plan['groups']):
        width = int(np.ceil(max(data['lengths'][group]) / plan['extraction']['pad_multiple'])
                    * plan['extraction']['pad_multiple'])
        costs.append((number, len(group) * width, len(group) * width * width))
    chosen = sorted({0, max(costs, key=lambda v: v[1])[0], max(costs, key=lambda v: v[2])[0]})
    checks = []
    for number in chosen:
        _barrier(output, split)
        chunk = next(c for c in plan['chunks'] if c['group_start'] <= number < c['group_stop'])
        reference = _parent_chunk(parent, split, parent_plan, data, chunk)
        group = np.asarray(plan['groups'][number], np.int64)
        batch = clean.base.legacy.make_batch(data, group, tokenizer, plan['extraction'], device=device)
        if str(device).startswith('cuda'):
            torch.cuda.reset_peak_memory_stats()
        mean, last, tokens = capture(batch)
        mean_again, last_again, tokens_again = capture(batch)
        check = dict(group=number, rows=len(group), padded_width=int(batch['input_ids'].shape[1]),
                     **_compare_reference(last, tokens, reference, group),
                     repeated_mlp_mean_exact=bool(np.array_equal(mean, mean_again)),
                     repeated_last_exact=bool(np.array_equal(last, last_again)),
                     repeated_tokens_exact=bool(np.array_equal(tokens, tokens_again)))
        if str(device).startswith('cuda'):
            check.update(peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                         peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
        checks.append(check)
        if not (check['last']['exact'] and check['final_tokens']['exact']
                and check['repeated_mlp_mean_exact'] and check['repeated_last_exact']
                and check['repeated_tokens_exact']):
            dump(Path(output) / 'workers' / f'{worker}.calibration_failed.json',
                 dict(passed=False, split=split, checks=checks))
            raise RuntimeError('Original-batch MLP extraction calibration failed')
    result = dict(passed=True, split=split, checks=checks, original_microbatches_preserved=True,
                  protocol_sha256=sha(Path(output) / 'protocol.json'), completed_unix=time.time())
    dump(Path(output) / 'workers' / f'{worker}.calibration.json', result)
    return result


def extract_worker(output, split, worker_id, device='cuda'):
    """Extract on the single GPU already admitted by the study runner."""
    output = Path(output).resolve()
    _barrier(output, split)
    prepare(output, split)
    protocol, parent, parent_plan, plan, data = _prepared(output, split)
    # No card discovery, foreign-process signals, or alternate admission path.
    _admit(output, worker_id, device)
    model, backbone, tokenizer = clean._setup_model(parent)
    kernel = runtime.DeterministicKernelPath(require_fla=read(parent / 'protocol.json')['model_type'] == 'qwen3_5')
    capture = MeanCapture(backbone)
    try:
        _calibration(output, split, worker_id, plan, data, parent, parent_plan,
                     capture, tokenizer, device)
        while True:
            _barrier(output, split)
            claim = _claim(output, split, plan, worker_id)
            if claim is None:
                if _finalize(output, split, plan):
                    break
                # Other admitted workers own the remaining immutable chunks.
                # Keep this already loaded model instead of repeatedly exiting
                # and letting the runner reload it while those claims are live.
                dump(_folder(output, split) / 'workers' / f'{worker_id}.progress.json',
                     dict(split=split, state='waiting_for_claimed_chunks', updated_unix=time.time()))
                time.sleep(min(1., max(.05, float(protocol.get('poll_seconds', .25)))))
                continue
            _extract_chunk(output, split, worker_id, claim, plan, data, parent, parent_plan,
                           capture, tokenizer, device)
            dump(output / 'workers' / f'{worker_id}.mean_progress.json',
                 dict(split=split, chunk_id=claim['chunk']['chunk_id'], updated_unix=time.time()))
        dump(_folder(output, split) / 'workers' / f'{worker_id}.kernels.json', kernel.snapshot())
    except torch.cuda.OutOfMemoryError:
        dump(Path(output) / 'workers' / f'{worker_id}.resource_insufficient.json',
             dict(reason='Original parent microbatch exceeds the admitted memory budget',
                  split=split, original_microbatches_preserved=True, oom_regrouping=False,
                  partial_chunk_committed=False, protocol_sha256=sha(Path(output) / 'protocol.json'),
                  updated_unix=time.time()))
        raise
    finally:
        capture.close()
        del capture, model, backbone
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()


def progress(output, split):
    protocol, parent, parent_plan, plan, data = _prepared(output, split)
    done = [_receipt(output, split, plan, c) for c in plan['chunks']]
    return dict(split=split, rows=plan['rows'], chunks=len(done),
                committed_chunks=sum(v is not None for v in done),
                committed_rows=sum(c['rows'] for c, v in zip(plan['chunks'], done) if v is not None),
                complete=(_folder(output, split) / 'manifest.json').exists())


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('command', choices=('prepare', 'worker', 'finalize', 'progress'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--split', choices=SPLITS, required=True)
    parser.add_argument('--worker-id')
    args = parser.parse_args()
    if args.command == 'prepare':
        p = prepare(args.output, args.split)
        result = dict(split=args.split, rows=p['rows'], chunks=len(p['chunks']))
    elif args.command == 'worker':
        if not args.worker_id:
            parser.error('worker requires --worker-id and the study admission ledger')
        extract_worker(args.output, args.split, args.worker_id)
        result = progress(args.output, args.split)
    elif args.command == 'finalize':
        _, _, _, p, _ = _prepared(args.output, args.split)
        result = dict(complete=_finalize(args.output, args.split, p))
    else:
        result = progress(args.output, args.split)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()

