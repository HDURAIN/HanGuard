"""Chunked inference through the unmodified llm-siren 0.2.0 content API.

GPU admission belongs to the parent runner. This module neither selects cards
nor trains components, changes thresholds, renders templates, or truncates text.
The released guard owns its native cleaning, 512-token limit and 0.5 threshold.
"""
from __future__ import annotations

from importlib.metadata import version
import math
import numbers
import os
from pathlib import Path
import re
import time

import pandas as pd
import torch


RUNTIME_VERSION = '0.2.0'
BASE_MODEL_ID = 'Qwen/Qwen3-4B'
BASE_MODEL_REVISION = '1cfa9a7208912126459214e8b04321603b3df60c'
PREDICTION_COLUMNS = ('row_index', 'base_id', 'score', 'is_harmful', 'threshold')


def _offline_runtime():
    # The runner may already have imported HF during preparation. Set both the
    # environment and the live HF flag; model/API behavior is otherwise intact.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    from huggingface_hub import constants
    constants.HF_HUB_OFFLINE = True


def _native_guard_class():
    from siren_guard import SirenGuard
    return SirenGuard


def _native_configuration(protocol, read):
    if version('llm-siren') != RUNTIME_VERSION:
        raise ValueError('Native comparison requires the registered llm-siren 0.2.0 runtime')
    if protocol.get('dtype', 'bf16') not in (
            'bf16', 'bfloat16', 'bfloat16 backbone; original float32 MLP'):
        raise ValueError('Native SIREN protocol must use bfloat16 backbone inference')
    head = Path(protocol['head_path']).resolve()
    config = read(head / 'siren_config.json')
    base = config.get('base_model', {})
    inference = config.get('inference', {})
    if (base.get('model_id') != BASE_MODEL_ID
            or base.get('revision') != BASE_MODEL_REVISION
            or config.get('task', 'content') != 'content'):
        raise ValueError('Released SIREN head/base identity does not match the native comparison')
    if (inference.get('max_length') != 512 or inference.get('default_threshold') != .5
            or protocol.get('max_length') != 512 or protocol.get('threshold') != .5):
        raise ValueError('Native length and threshold must remain the released 512 and 0.5 defaults')
    return config


def _load_inputs(output, protocol):
    frame = pd.read_parquet(output / 'inputs.parquet')
    required = {'row_index', 'base_id', 'group_id', 'source', 'prompt', 'label',
                'raw_tokens', 'native_tokens', 'was_truncated'}
    if not required.issubset(frame):
        raise ValueError('Prepared native inputs are missing registered fields')
    if (len(frame) != protocol['rows'] or not frame.row_index.is_unique
            or not frame.base_id.is_unique or frame.base_id.isna().any()
            or any(isinstance(v, bool) or not isinstance(v, numbers.Integral)
                   for v in frame.row_index.tolist())
            or set(frame.row_index.tolist()) != set(range(protocol['rows']))
            or not frame.prompt.map(lambda v: isinstance(v, str)).all()
            or not frame.label.isin([0, 1]).all()):
        raise ValueError('Prepared native row identities, labels or text are invalid')
    return frame.set_index('row_index', drop=False)


def _prediction(row, result, threshold):
    try:
        score, decision, actual_threshold = result.score, result.is_harmful, result.threshold
    except AttributeError:
        raise ValueError('Native score_batch must return ScoreResult records') from None
    if (isinstance(score, bool) or not isinstance(score, numbers.Real)
            or not math.isfinite(float(score)) or not 0 <= float(score) <= 1
            or isinstance(actual_threshold, bool)
            or not isinstance(actual_threshold, numbers.Real)
            or not math.isfinite(float(actual_threshold))
            or float(actual_threshold) != threshold
            or not isinstance(decision, bool)
            or decision != (float(score) >= threshold)):
        raise ValueError('Native score, threshold or harmful decision violates the released API contract')
    return dict(row_index=int(row['row_index']), base_id=str(row['base_id']),
                score=float(score), is_harmful=decision, threshold=float(actual_threshold))


def run_worker(output, worker_id, gpu_index, device='cuda'):
    """Load one official guard, score claimed chunks and commit numeric results.

    The caller must finish GPU admission first. CPU is accepted for runtime
    stubs, but this function never changes or initializes a CUDA device itself.
    """
    from scripts.hanguard.siren_native_eval import (
        verify, claim_chunk, commit_chunk, read, write, sha,
    )

    output = Path(output).resolve()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', worker_id):
        raise ValueError('Invalid native worker ID')
    protocol = verify(output)
    config = _native_configuration(protocol, read)
    batch_size = protocol['batch_size']
    if (isinstance(batch_size, bool) or not isinstance(batch_size, int)
            or batch_size < 1):
        raise ValueError('Native batch size must be a positive integer')
    inputs = _load_inputs(output, protocol)
    input_sha = sha(output / 'inputs.parquet')
    _offline_runtime()
    started = time.monotonic()
    chunks_committed = batches_completed = rows_committed = 0
    progress_path = output / 'workers' / f'{worker_id}.progress.json'

    def update(state, **details):
        write(progress_path, dict(
            state=state, worker_id=worker_id, physical_gpu=gpu_index,
            device=str(device), native_runtime=RUNTIME_VERSION,
            protocol_sha256=sha(output / 'protocol.json'), input_sha256=input_sha,
            chunks_committed=chunks_committed, batches_completed=batches_completed,
            rows_committed=rows_committed, elapsed_seconds=time.monotonic() - started,
            updated_unix=time.time(), **details))

    update('loading_official_guard')
    guard = _native_guard_class().from_pretrained(
        protocol['head_path'], device=device, dtype=torch.bfloat16,
        cache_dir=protocol['cache_dir'])
    try:
        if (guard.default_threshold != .5 or guard._max_length != 512
                or guard.base_model_id != BASE_MODEL_ID or guard._config != config):
            raise ValueError('Loaded official guard differs from the frozen native head configuration')
        while True:
            verify(output)
            claim = claim_chunk(output, worker_id)
            if claim is None:
                update('finished_available_chunks')
                return dict(worker_id=worker_id, chunks_committed=chunks_committed,
                            rows_committed=rows_committed, batches_completed=batches_completed)
            indices = claim.get('rows')
            if (not isinstance(indices, list) or not indices
                    or any(isinstance(v, bool) or not isinstance(v, numbers.Integral) for v in indices)
                    or len(indices) != len(set(indices)) or not set(indices).issubset(inputs.index)):
                raise ValueError('Native chunk has invalid, duplicate or unknown row identities')
            groups = claim.get('batches')
            if groups is None:
                groups = [indices[start:start + batch_size]
                          for start in range(0, len(indices), batch_size)]
            if (not isinstance(groups, list) or not groups
                    or any(not isinstance(group, list) or not 0 < len(group) <= batch_size for group in groups)
                    or [row for group in groups for row in group] != indices):
                raise ValueError('Native chunk batches do not preserve the registered row order')
            records = []
            for group in groups:
                selected = inputs.loc[group]
                # No threshold, max_length, chat template or preprocessing override.
                results = guard.score_batch(selected.prompt.tolist())
                if not isinstance(results, (list, tuple)) or len(results) != len(selected):
                    raise ValueError('Native score_batch result count does not match its inputs')
                records.extend(_prediction(row, result, .5)
                               for (_, row), result in zip(selected.iterrows(), results))
                batches_completed += 1
                update('scoring', chunk_id=claim['chunk_id'],
                       chunk_rows=len(indices), chunk_rows_scored=len(records))
            verify(output)
            if sha(output / 'inputs.parquet') != input_sha:
                raise ValueError('Prepared native inputs changed while scoring')
            frame = pd.DataFrame.from_records(records, columns=PREDICTION_COLUMNS)
            commit_chunk(output, claim, frame, worker_id)
            chunks_committed += 1
            rows_committed += len(frame)
            update('chunk_committed', chunk_id=claim['chunk_id'])
    except BaseException as error:
        update('failed', error_type=type(error).__name__)
        raise
    finally:
        guard.close()
