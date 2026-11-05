"""Task-adapted CAML and Query2Label heads for fixed token representations.

These are supervised classification heads, not native medical/image models.
CAML preserves convolution, label-wise pooling and independent linear scoring.
Query2Label preserves label-position queries, cross-attention decoder layers
without self-attention, and independent label classifiers. Its position encoding
is one-dimensional for text. Neither head includes multi-layer fusion.

References:
https://aclanthology.org/N18-1100/
https://github.com/jamesmullenbach/caml-mimic
https://arxiv.org/abs/2107.10834
https://github.com/SlongLiu/query2labels
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def parameter_count(module: nn.Module, trainable_only: bool = True) -> int:
    return sum(p.numel() for p in module.parameters()
               if p.requires_grad or not trainable_only)


class _TokenHead(nn.Module):
    def __init__(self, hidden_size, width, num_classes, dropout, seed):
        super().__init__()
        if hidden_size < 1 or width < 1 or num_classes not in (2, 5):
            raise ValueError('Positive hidden_size/width and num_classes=2 or 5 required')
        if not 0 <= dropout < 1 or int(seed) < 0:
            raise ValueError('Dropout must be in [0,1) and seed must be nonnegative')
        self.hidden_size, self.width = int(hidden_size), int(width)
        self.num_classes, self.seed = int(num_classes), int(seed)
        self.dropout_rate = float(dropout)

    def _valid_tokens(self, tokens, mask):
        if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 3
                or tokens.shape[0] < 1 or tokens.shape[1] < 1
                or tokens.shape[2] != self.hidden_size
                or not tokens.is_floating_point()):
            raise ValueError('Expected nonempty floating token states [batch,tokens,hidden_size]')
        if (not isinstance(mask, torch.Tensor) or mask.shape != tokens.shape[:2]
                or mask.device != tokens.device):
            raise ValueError('Token states and aligned mask must share a device')
        valid = mask.bool()
        if not valid.any(dim=1).all():
            raise ValueError('Every input needs at least one valid token')
        # NaN/Inf padding must be cleared before normalization and projections.
        raw = tokens.masked_fill(~valid[..., None], 0.).float()
        return raw, valid

    def parameter_count(self, trainable_only=True):
        return parameter_count(self, trainable_only=trainable_only)

    def _common_metadata(self):
        return dict(hidden_size=self.hidden_size, width=self.width,
                    num_classes=self.num_classes, seed=self.seed,
                    dropout=self.dropout_rate, trainable_parameters=self.parameter_count(),
                    parameters=self.parameter_count(), output='raw_logits',
                    objective='softmax_cross_entropy', dtype='float32',
                    backbone_frozen=True, has_fusion=False, token_truncation=False,
                    input='L32_all_valid_tokens', task_adapted=True)


class CAMLHead(_TokenHead):
    """Projected frozen tokens -> CNN -> per-label attention/linear scoring."""
    def __init__(self, hidden_size, width=128, num_classes=5, dropout=.1,
                 seed=42, kernel_size=3):
        super().__init__(hidden_size, width, num_classes, dropout, seed)
        if int(kernel_size) != kernel_size or kernel_size < 1 or kernel_size % 2 != 1:
            raise ValueError('CAML requires a positive odd kernel_size for same-length convolution')
        self.kernel_size = int(kernel_size)
        # Only the CPU generator is changed, and the caller's state is restored.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.input_project = nn.Linear(self.hidden_size, self.width)
            self.input_dropout = nn.Dropout(self.dropout_rate)
            self.conv = nn.Conv1d(self.width, self.width, self.kernel_size,
                                  padding=self.kernel_size // 2)
            self.attention_vectors = nn.Parameter(torch.empty(self.num_classes, self.width))
            self.classifier_weight = nn.Parameter(torch.empty(self.num_classes, self.width))
            self.classifier_bias = nn.Parameter(torch.zeros(self.num_classes))
            nn.init.xavier_uniform_(self.conv.weight)
            nn.init.xavier_uniform_(self.attention_vectors)
            nn.init.xavier_uniform_(self.classifier_weight)

    def _representations(self, raw, valid):
        projected = self.input_project(F.layer_norm(raw, (self.hidden_size,)))
        projected = self.input_dropout(projected).masked_fill(~valid[..., None], 0.)
        values = torch.tanh(self.conv(projected.transpose(1, 2))).transpose(1, 2)
        values = values.masked_fill(~valid[..., None], 0.)
        scores = torch.einsum('cw,btw->bct', self.attention_vectors, values)
        attention = scores.masked_fill(~valid[:, None, :], -torch.inf).softmax(-1)
        pooled = torch.einsum('bct,btw->bcw', attention, values)
        return pooled, attention

    def forward(self, tokens, mask):
        raw, valid = self._valid_tokens(tokens, mask)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            pooled, _ = self._representations(raw, valid)
            return (pooled * self.classifier_weight).sum(-1) + self.classifier_bias

    def attention_weights(self, tokens, mask):
        raw, valid = self._valid_tokens(tokens, mask)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            return self._representations(raw, valid)[1]

    def metadata(self):
        return dict(self._common_metadata(), architecture='caml_frozen_token_adaptation_v1',
                    arm='caml', kernel_size=self.kernel_size,
                    nonlinearity='tanh', label_attention='independent_dot_product',
                    classifier='independent_per_label_linear', description_regularization=False,
                    adaptations=['frozen_llm_tokens_with_linear_input_projection',
                                 'valid_token_mask', 'mutually_exclusive_softmax_ce'])


def sinusoidal_text_positions(valid, width):
    """1D sine/cosine positions indexed by valid-token rank, starting at zero."""
    positions = (valid.long().cumsum(1) - 1).clamp_min(0).float()
    frequencies = torch.exp(torch.arange(0, width, 2, device=valid.device,
                                         dtype=torch.float32) * (-math.log(10000.) / width))
    phase = positions[..., None] * frequencies
    result = torch.zeros(*valid.shape, width, device=valid.device, dtype=torch.float32)
    result[..., 0::2] = phase.sin()
    result[..., 1::2] = phase[..., :result[..., 1::2].shape[-1]].cos()
    return result.masked_fill(~valid[..., None], 0.)


class _CrossAttentionDecoderLayer(nn.Module):
    """Post-norm Q2L decoder without self-attention, with separate query positions."""
    def __init__(self, width, nheads, ffn_width, dropout):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(width, nheads, dropout=dropout,
                                                      batch_first=True)
        self.linear1, self.linear2 = nn.Linear(width, ffn_width), nn.Linear(ffn_width, width)
        self.activation_dropout = nn.Dropout(dropout)
        self.residual_dropout1, self.residual_dropout2 = nn.Dropout(dropout), nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)

    def forward(self, target, memory, positions, query_positions, valid, need_weights=False):
        update, attention = self.cross_attention(
            target + query_positions, memory + positions, memory,
            key_padding_mask=~valid, need_weights=need_weights, average_attn_weights=True)
        target = self.norm1(target + self.residual_dropout1(update))
        update = self.linear2(self.activation_dropout(F.relu(self.linear1(target))))
        return self.norm2(target + self.residual_dropout2(update)), attention


class Query2LabelHead(_TokenHead):
    """Text-adapted Q2L cross-attention decoder with independent class scoring."""
    def __init__(self, hidden_size, width=128, num_classes=5, dropout=.1,
                 seed=42, nheads=4, decoder_layers=2, ffn_width=512):
        super().__init__(hidden_size, width, num_classes, dropout, seed)
        if (nheads < 1 or width % nheads or decoder_layers < 1 or ffn_width < 1
                or any(int(v) != v for v in (nheads, decoder_layers, ffn_width))):
            raise ValueError('Positive integer decoder settings and width divisible by nheads required')
        self.nheads, self.decoder_layers = int(nheads), int(decoder_layers)
        self.ffn_width = int(ffn_width)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.input_project = nn.Linear(self.hidden_size, self.width)
            self.class_queries = nn.Embedding(self.num_classes, self.width)
            self.decoder = nn.ModuleList([
                _CrossAttentionDecoderLayer(self.width, self.nheads, self.ffn_width,
                                            self.dropout_rate)
                for _ in range(self.decoder_layers)])
            self.decoder_norm = nn.LayerNorm(self.width)
            self.classifier_weight = nn.Parameter(torch.empty(self.num_classes, self.width))
            self.classifier_bias = nn.Parameter(torch.zeros(self.num_classes))
            nn.init.xavier_uniform_(self.classifier_weight)

    def _representations(self, raw, valid, need_weights=False):
        memory = self.input_project(F.layer_norm(raw, (self.hidden_size,)))
        memory = memory.masked_fill(~valid[..., None], 0.)
        positions = sinusoidal_text_positions(valid, self.width)
        query_positions = self.class_queries.weight[None].expand(len(raw), -1, -1)
        # Q2L supplies learned label embeddings as query positions at every layer.
        target = torch.zeros_like(query_positions)
        attention = None
        for index, layer in enumerate(self.decoder):
            target, attention = layer(target, memory, positions, query_positions, valid,
                                      need_weights=need_weights and index == self.decoder_layers - 1)
        return self.decoder_norm(target), attention

    def forward(self, tokens, mask):
        raw, valid = self._valid_tokens(tokens, mask)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            pooled, _ = self._representations(raw, valid)
            return (pooled * self.classifier_weight).sum(-1) + self.classifier_bias

    def attention_weights(self, tokens, mask):
        raw, valid = self._valid_tokens(tokens, mask)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            return self._representations(raw, valid, need_weights=True)[1]

    def metadata(self):
        return dict(self._common_metadata(), architecture='query2label_text_adaptation_v1',
                    arm='query2label', nheads=self.nheads, decoder_layers=self.decoder_layers,
                    ffn_width=self.ffn_width, encoder_layers=0, self_attention=False,
                    position_encoding='1d_sinusoidal_valid_token_rank_base10000',
                    query_parameterization='learned_class_embedding_as_decoder_query_positions',
                    decoder_target_initialization='zeros', decoder_norm='post_norm_then_final_norm',
                    classifier='independent_per_label_linear',
                    adaptations=['frozen_llm_token_memory', '1d_text_sinusoidal_positions',
                                 'mutually_exclusive_softmax_ce'])
