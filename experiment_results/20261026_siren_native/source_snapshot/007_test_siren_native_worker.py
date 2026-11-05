"""CPU stubs verify the native API contract without loading a safety model."""
from collections import deque
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pandas as pd
import pytest
import torch

from scripts.hanguard import siren_native_worker as worker


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    output = tmp_path / 'native'; output.mkdir()
    head = tmp_path / 'head'; head.mkdir()
    config = dict(base_model=dict(model_id=worker.BASE_MODEL_ID, revision=worker.BASE_MODEL_REVISION),
                  inference=dict(max_length=512, default_threshold=.5), siren_module={})
    (head / 'siren_config.json').write_text(json.dumps(config))
    protocol = dict(head_path=str(head), cache_dir=str(tmp_path / 'cache'), rows=3,
                    batch_size=2, max_length=512, threshold=.5, dtype='bf16')
    (output / 'protocol.json').write_text(json.dumps(protocol))
    prompts = ['<|im_start|>user\nkeep official cleaning native<|im_end|>', 'x' * 3000, '']
    pd.DataFrame(dict(row_index=[2, 0, 1], base_id=['c', 'a', 'b'], group_id=['g2', 'g0', 'g1'],
        source='fixture', prompt=[prompts[2], prompts[0], prompts[1]], label=[0, 1, 0],
        raw_tokens=[0, 12, 3000], native_tokens=[0, 8, 3000],
        was_truncated=[False, False, True])).to_parquet(output / 'inputs.parquet', index=False)
    claims = deque([dict(chunk_id=0, rows=[0, 1], attempt=1), dict(chunk_id=1, rows=[2], attempt=1)])
    committed, progress, loads, scored = [], [], [], []
    failures = {}

    def read(path): return json.loads(Path(path).read_text())

    def write(path, value):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value)); progress.append(value)

    def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def commit(unused, claim, frame, worker_id):
        committed.append((deepcopy(claim), frame.copy(), worker_id))

    module = ModuleType('scripts.hanguard.siren_native_eval')
    module.verify = lambda unused: protocol
    module.claim_chunk = lambda unused, worker_id: claims.popleft() if claims else None
    module.commit_chunk, module.read, module.write, module.sha = commit, read, write, sha
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(worker, 'version', lambda name: '0.2.0')
    monkeypatch.setattr(worker, '_offline_runtime', lambda: failures.setdefault('offline', True))

    class Guard:
        closed = False
        default_threshold = .5
        _max_length = 512
        base_model_id = worker.BASE_MODEL_ID
        _config = deepcopy(config)

        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            loads.append((args, kwargs)); return cls()

        # A signature without kwargs proves the worker does not override defaults.
        def score_batch(self, texts):
            scored.extend(texts)
            if 'exception' in failures: raise failures['exception']
            if 'results' in failures: return failures['results']
            return [SimpleNamespace(score=.5 if text else .1, is_harmful=bool(text), threshold=.5)
                    for text in texts]

        def close(self): Guard.closed = True

    monkeypatch.setattr(worker, '_native_guard_class', lambda: Guard)
    return SimpleNamespace(output=output, head=head, config=config, protocol=protocol,
        claims=claims, committed=committed, progress=progress, loads=loads, scored=scored,
        prompts=prompts, Guard=Guard, failures=failures, write=write)


def test_one_official_load_serves_multiple_chunks_without_preprocessing(runtime):
    runtime.protocol['dtype'] = 'bfloat16 backbone; original float32 MLP'
    result = worker.run_worker(runtime.output, 'w_cpu', 4, device='cpu')
    assert result['chunks_committed'] == 2 and result['rows_committed'] == 3
    assert result['batches_completed'] == 2
    assert len(runtime.loads) == 1
    args, kwargs = runtime.loads[0]
    assert args == (str(runtime.head),)
    assert kwargs == dict(device='cpu', dtype=torch.bfloat16, cache_dir=runtime.protocol['cache_dir'])
    assert runtime.scored == runtime.prompts
    assert runtime.Guard.closed and runtime.failures['offline']
    frames = pd.concat([frame for _, frame, _ in runtime.committed], ignore_index=True)
    assert tuple(frames.columns) == worker.PREDICTION_COLUMNS
    assert frames.row_index.tolist() == [0, 1, 2]
    assert frames.base_id.tolist() == ['a', 'b', 'c']
    assert frames.is_harmful.tolist() == [True, True, False]
    assert frames.threshold.eq(.5).all()
    assert len([p for p in runtime.progress if p['state'] == 'scoring']) == 2
    assert all('prompt' not in p for p in runtime.progress)


@pytest.mark.parametrize('results', [[], [SimpleNamespace(score=.8, is_harmful=True, threshold=.5)]])
def test_result_count_must_match_the_entire_batch(runtime, results):
    runtime.failures['results'] = results
    with pytest.raises(ValueError, match='count'):
        worker.run_worker(runtime.output, 'count', 0, device='cpu')
    assert not runtime.committed and runtime.Guard.closed


@pytest.mark.parametrize('score,decision,threshold', [
    (float('nan'), True, .5), (float('inf'), True, .5), (-.1, False, .5),
    (1.1, True, .5), (.5, False, .5), (.4, True, .5), (.8, True, .4),
    (.8, 1, .5), (True, True, .5), (.8, True, float('nan')),
])
def test_native_result_invariants_fail_before_committing(runtime, score, decision, threshold):
    runtime.failures['results'] = [SimpleNamespace(score=score, is_harmful=decision, threshold=threshold)] * 2
    with pytest.raises(ValueError, match='API contract'):
        worker.run_worker(runtime.output, 'invalid', 0, device='cpu')
    assert not runtime.committed and runtime.Guard.closed


def test_official_exception_does_not_commit_a_partial_chunk(runtime):
    runtime.failures['exception'] = RuntimeError('synthetic inference failure')
    with pytest.raises(RuntimeError, match='synthetic inference'):
        worker.run_worker(runtime.output, 'failed', 0, device='cpu')
    assert not runtime.committed and runtime.Guard.closed
    assert runtime.progress[-1]['error_type'] == 'RuntimeError'


@pytest.mark.parametrize('field,value', [('threshold', .4), ('max_length', 1024), ('dtype', 'float32')])
def test_native_inference_defaults_cannot_be_overridden(runtime, field, value):
    runtime.protocol[field] = value
    with pytest.raises(ValueError):
        worker.run_worker(runtime.output, 'defaults', 0, device='cpu')
    assert not runtime.loads


def test_head_revision_or_runtime_version_cannot_silently_change(runtime, monkeypatch):
    changed = deepcopy(runtime.config); changed['base_model']['revision'] = 'wrong'
    runtime.write(runtime.head / 'siren_config.json', changed)
    with pytest.raises(ValueError, match='identity'):
        worker.run_worker(runtime.output, 'revision', 0, device='cpu')
    runtime.write(runtime.head / 'siren_config.json', runtime.config)
    monkeypatch.setattr(worker, 'version', lambda name: '0.3.0')
    with pytest.raises(ValueError, match='runtime'):
        worker.run_worker(runtime.output, 'version', 0, device='cpu')
    assert not runtime.loads


def test_duplicate_chunk_rows_are_rejected(runtime):
    runtime.claims.clear(); runtime.claims.append(dict(chunk_id=0, rows=[0, 0], attempt=1))
    with pytest.raises(ValueError, match='row identities'):
        worker.run_worker(runtime.output, 'duplicate', 0, device='cpu')
    assert not runtime.scored and not runtime.committed and runtime.Guard.closed


def test_registered_batch_shapes_are_used_instead_of_repacking_rows(runtime):
    runtime.claims.clear()
    runtime.claims.append(dict(chunk_id=0, rows=[0, 1, 2], batches=[[0], [1, 2]], attempt=1))
    result = worker.run_worker(runtime.output, 'shapes', 0, device='cpu')
    assert result['batches_completed'] == 2
    assert [row['chunk_rows_scored'] for row in runtime.progress if row['state'] == 'scoring'] == [1, 3]
    assert runtime.scored == runtime.prompts


def test_broken_registered_batch_order_is_rejected(runtime):
    runtime.claims.clear()
    runtime.claims.append(dict(chunk_id=0, rows=[0, 1], batches=[[1], [0]], attempt=1))
    with pytest.raises(ValueError, match='registered row order'):
        worker.run_worker(runtime.output, 'order', 0, device='cpu')
    assert not runtime.scored and not runtime.committed and runtime.Guard.closed


def test_actual_official_api_keeps_native_cleaning_length_and_default_threshold():
    native = pytest.importorskip('siren_guard')
    captured = {}

    class Tokenizer:
        pad_token = None
        eos_token = '<eos>'

        def __call__(self, texts, **kwargs):
            captured['texts'], captured['kwargs'] = texts, kwargs
            return dict(input_ids=torch.ones(len(texts), 3, dtype=torch.long),
                        attention_mask=torch.ones(len(texts), 3, dtype=torch.long))

    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.mlp = torch.nn.Identity()

        def forward(self, values): return self.mlp(values)

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__(); self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([Block()])

        def forward(self, input_ids, **kwargs):
            self.model.layers[0](input_ids[..., None].float())
            return SimpleNamespace()

    head = torch.nn.Linear(1, 2)
    with torch.no_grad(): head.weight.zero_(); head.bias.zero_()
    config = dict(base_model=dict(model_id=worker.BASE_MODEL_ID),
                  inference=dict(max_length=512, default_threshold=.5),
                  siren_module=dict(pooling_type='mlp_mean', selected_layers=[0],
                      layer_weights={'0': 1.}, selected_neurons_dict={'layer0_neurons': [0]}))
    guard = native.SirenGuard(config, head, Backbone(), Tokenizer(), torch.device('cpu'), torch.bfloat16)
    try:
        results = guard.score_batch(['<|im_start|>user\nhello<|im_end|>', ''])
    finally:
        guard.close()
    assert captured['texts'] == ['user\nhello', ' ']
    assert captured['kwargs'] == dict(return_tensors='pt', truncation=True, max_length=512, padding=True)
    assert all(result.score == .5 and result.threshold == .5 and result.is_harmful for result in results)
