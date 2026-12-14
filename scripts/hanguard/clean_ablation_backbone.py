"""Frozen Qwen3.5 loading, runtime identity and untruncated feature batches."""
from __future__ import annotations

import hashlib
import importlib.metadata
import math
from pathlib import Path
import sys
from typing import Any, Sequence

import numpy as np
import torch

from scripts.hanguard import remediated_dataset_contract as contract


def check_stop(study):
    for directory in (Path(study), Path(study).parent):
        p = directory / 'STOP'
        if p.exists():
            raise RuntimeError(f'Fresh frozen-base run stopped: {p.read_text().strip()}')


def runtime_identity():
    versions = {}
    for name in ('torch', 'transformers', 'tokenizers', 'triton',
                 'causal-conv1d', 'flash-linear-attention', 'numpy', 'pandas'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=str(Path(sys.executable).absolute()), prefix=sys.prefix,
                versions=versions, torch_cuda=torch.version.cuda)


def validate_metadata(frame, split):
    required = {'base_id', 'group_id', 'source', 'prompt_harm_label', 'split',
                'category_id', 'type_label_mask'}
    if not required <= set(frame):
        raise ValueError(f'{split}: missing fields {required - set(frame)}')
    if not len(frame) or not frame.base_id.is_unique or frame.base_id.isna().any():
        raise ValueError(f'{split}: empty or repeated sample identity')
    if frame.group_id.isna().any() or frame.group_id.astype(str).eq('').any():
        raise ValueError(f'{split}: missing group identity')
    if not frame.split.eq(split).all():
        raise ValueError(f'{split}: mixed split membership')
    contract.label_arrays(frame, require_type_mask=True)


def ordered_base_id_sha256(base_ids: Sequence[Any]) -> str:
    values = [str(value) for value in base_ids]
    return hashlib.sha256(("\n".join(values) + "\n").encode("utf-8")).hexdigest()


def microbatches(indices, lengths, token_budget: int, max_micro: int,
                 pad_multiple: int = 32) -> list[np.ndarray]:
    """Partition without dropping/reordering text; limit padded token workload."""
    indices = np.asarray(indices, dtype=np.int64)
    lengths = np.asarray(lengths)
    if token_budget < 1 or max_micro < 1 or pad_multiple < 1:
        raise ValueError('Positive batching limits required')
    result = []
    start = 0
    while start < len(indices):
        size = 1
        while size * 2 <= min(max_micro, len(indices) - start):
            candidate = int(lengths[indices[start:start + size * 2]].max())
            padded = math.ceil(candidate / pad_multiple) * pad_multiple
            if padded * (size * 2) > token_budget:
                break
            size *= 2
        # Every microbatch uses a power-of-two size. Even an input longer than
        # the workload budget is retained whole as a singleton.
        result.append(indices[start:start + size])
        start += size
    return result


def make_batch(data: dict, indices, tokenizer, protocol: dict, device='cuda'):
    rows = []
    for i in indices:
        tokens = data['encoded'][int(i)]
        rows.append({'input_ids': tokens, 'attention_mask': [1] * len(tokens)})
    batch = tokenizer.pad(rows, padding=True, pad_to_multiple_of=protocol['pad_multiple'],
                          return_tensors='pt')
    expected = torch.tensor(data['lengths'][indices], dtype=torch.long)
    if not torch.equal(batch['attention_mask'].sum(1), expected):
        raise ValueError('Tokenizer changed full input lengths')
    return batch.to(device)


def load_base_model(model_path, **kwargs):
    """Load the original multimodal checkpoint in BF16, including its language model."""
    from transformers import Qwen3_5ForConditionalGeneration
    kwargs.setdefault('dtype', 'bfloat16')
    return Qwen3_5ForConditionalGeneration.from_pretrained(model_path, **kwargs)


def load_frozen_backbone(protocol):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(protocol['model_path'], local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'right'
    if protocol['model_type'] != 'qwen3_5':
        raise ValueError('The registered backbone must be Qwen3.5')
    model = load_base_model(protocol['model_path'], local_files_only=True,
                            device_map={'': 0}, attn_implementation='sdpa')
    backbone = model.model.language_model
    model.eval().requires_grad_(False)
    model.config.use_cache = False
    if hasattr(model.config, 'text_config'):
        model.config.text_config.use_cache = False
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise AssertionError('The foundation backbone must be completely frozen')
    if any('lora_' in name for name, _ in model.named_parameters()):
        raise AssertionError('An adapter was unexpectedly loaded')
    if len(backbone.layers) != protocol['num_layers']:
        raise ValueError('Backbone block count differs from registered model')
    return model, backbone, tokenizer
