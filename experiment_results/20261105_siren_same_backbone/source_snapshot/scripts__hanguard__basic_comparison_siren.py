"""SIREN-style sparse probes and weighted cross-layer classification.

The input is the *raw mean over valid tokens* of each frozen decoder block,
not its last token.  No standardization, LayerNorm or backbone update is
introduced here.  The independent experiment driver owns train/validation
splits, coefficient selection, checkpoint selection and test barriers.

Reference: CSSLab/SIREN, train/train_general_siren.py and model_hooks.py,
commit 88d71cbb4dd63cc61b4b6eeefefac38b6149addd.  This is a shared-backbone
reimplementation, with an explicit multiclass probe adaptation; it is not
an author-released checkpoint or a reproduction of its training budget.
"""
from __future__ import annotations

import copy
import math
import operator
from typing import Sequence

import torch
from torch import nn


REFERENCE_COMMIT = '88d71cbb4dd63cc61b4b6eeefefac38b6149addd'


def _positive_integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f'{name} must be a positive integer')
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(f'{name} must be a positive integer') from None
    if value < 1:
        raise ValueError(f'{name} must be a positive integer')
    return value


def _input_shape(features, num_layers, hidden_size):
    if (not isinstance(features, torch.Tensor) or features.ndim != 3
            or features.shape[0] < 1
            or features.shape[1:] != (num_layers, hidden_size)
            or not features.is_floating_point()):
        raise ValueError('Expected floating mean_features [batch,layers,hidden_size]')


class SirenLayerProbes(nn.Module):
    """Independent FP32 softmax probes, vectorized across decoder layers.

    ``l1_penalty`` sums coefficients (and, by default, biases) per layer,
    then averages across layers to match a layer-averaged cross entropy.
    The binary importance uses the difference between the two softmax
    weights, preserving invariance to a common logit-weight shift.
    """

    def __init__(self, hidden_size: int, num_classes: int = 2,
                 num_layers: int = 32, seed: int = 42):
        super().__init__()
        self.hidden_size = _positive_integer(hidden_size, 'hidden_size')
        self.num_classes = _positive_integer(num_classes, 'num_classes')
        self.num_layers = _positive_integer(num_layers, 'num_layers')
        if self.num_classes < 2:
            raise ValueError('At least two mutually exclusive classes are required')
        self.seed = int(seed)
        self.weight = nn.Parameter(torch.empty(
            self.num_layers, self.num_classes, self.hidden_size, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(
            self.num_layers, self.num_classes, dtype=torch.float32))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            for layer in self.weight:
                nn.init.kaiming_normal_(layer, mode='fan_in', nonlinearity='relu')

    def forward(self, mean_features: torch.Tensor) -> torch.Tensor:
        _input_shape(mean_features, self.num_layers, self.hidden_size)
        with torch.autocast(device_type=mean_features.device.type, enabled=False):
            return (torch.einsum('bld,lcd->blc', mean_features.float(), self.weight.float())
                    + self.bias.float().unsqueeze(0))

    def l1_penalty(self, strength: float = 1., reduction: str = 'mean',
                   include_bias: bool = True) -> torch.Tensor:
        strength = float(strength)
        if not math.isfinite(strength) or strength < 0:
            raise ValueError('L1 strength must be finite and nonnegative')
        if reduction not in ('none', 'mean', 'sum'):
            raise ValueError('L1 reduction must be none, mean or sum')
        per_layer = self.weight.float().abs().sum(dim=(1, 2))
        if include_bias:
            per_layer = per_layer + self.bias.float().abs().sum(dim=1)
        per_layer = per_layer * strength
        if reduction == 'none':
            return per_layer
        return per_layer.mean() if reduction == 'mean' else per_layer.sum()

    def probe_importance(self) -> torch.Tensor:
        return probe_importance(self.weight)

    def metadata(self) -> dict:
        return dict(
            architecture='siren_vectorized_softmax_layer_probes_v1',
            hidden_size=self.hidden_size, num_layers=self.num_layers,
            num_classes=self.num_classes, seed=self.seed,
            feature='raw_valid_token_mean_per_decoder_block',
            feature_normalization='none', output='raw_logits_batch_layer_class',
            importance=('absolute_binary_logit_weight_difference' if self.num_classes == 2
                        else 'l2_norm_of_class_centered_weights'),
            l1_reduction='sum_per_layer_then_mean_across_layers',
            reference_commit=REFERENCE_COMMIT,
            trainable_parameters=sum(p.numel() for p in self.parameters()))


def probe_importance(weights: torch.Tensor) -> torch.Tensor:
    """Return shift-invariant coordinate salience [layers,hidden_size]."""
    values = torch.as_tensor(weights).detach().float()
    if values.ndim != 3 or values.shape[0] < 1 or values.shape[1] < 2 or values.shape[2] < 1:
        raise ValueError('Expected probe weights [layers,classes,hidden_size]')
    if not torch.isfinite(values).all():
        raise ValueError('Probe weights must be finite')
    if values.shape[1] == 2:
        return (values[:, 1] - values[:, 0]).abs()
    centered = values - values.mean(dim=1, keepdim=True)
    return centered.square().sum(dim=1).sqrt()


class NeuronSelection(list):
    """List-compatible selections carrying explicit zero-salience records."""

    def __init__(self, indices, eta, zero_layers):
        super().__init__([list(layer) for layer in indices])
        self.eta = float(eta)
        self.zero_layers = tuple(int(layer) for layer in zero_layers)

    def metadata(self):
        return dict(
            selection_rule='minimal_descending_cumulative_importance_mass',
            eta=self.eta, indices_zero_based=copy.deepcopy(list(self)),
            selected_per_layer=[len(layer) for layer in self],
            zero_importance_fallback='all_coordinates',
            zero_importance_layers_zero_based=list(self.zero_layers),
            tie_break='lower_coordinate_index_first', importance_split='train')


def select_neurons(weights_or_importance, eta: float = .9, *, split: str = 'train'):
    """Select each layer's minimum nonempty cumulative-importance prefix.

    Input may be nonnegative importances [L,D], or probe weights [L,C,D].
    A zero-importance layer conservatively retains all coordinates, rather
    than claiming an arbitrary coordinate is a selected safety neuron.
    No evaluation observations or test-set scores are consumed.
    """
    if split != 'train':
        raise ValueError('Neuron importance must come from training probe weights, never test data')
    eta = float(eta)
    if not math.isfinite(eta) or not 0 < eta <= 1:
        raise ValueError('eta must lie in (0,1]')
    values = torch.as_tensor(weights_or_importance).detach()
    if values.ndim == 3:
        values = probe_importance(values)
    if values.ndim == 1:
        values = values.unsqueeze(0)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError('Expected importance [layers,hidden_size] or probe weights [layers,classes,hidden_size]')
    values = values.to(device='cpu', dtype=torch.float64)
    if not torch.isfinite(values).all() or (values < 0).any():
        raise ValueError('Importance must be finite and nonnegative')
    selected, zeros = [], []
    for layer_idx, importance in enumerate(values):
        if not importance.any():
            selected.append(list(range(importance.numel())))
            zeros.append(layer_idx)
            continue
        order = torch.argsort(importance, descending=True, stable=True)
        cumulative = importance[order].cumsum(0)
        target = eta * cumulative[-1]
        count = min(int(torch.searchsorted(cumulative, target, right=False)) + 1,
                    importance.numel())
        selected.append(order[:count].tolist())
    return NeuronSelection(selected, eta, zeros)


def layer_weights(validation_macro_f1, min_weight: float = .1, *,
                  split: str = 'validation', return_metadata: bool = False):
    """Original min-max validation-score weights with a fixed lower bound."""
    if split != 'validation':
        raise ValueError('Layer weights must use validation Macro-F1, never test scores')
    min_weight = float(min_weight)
    if not math.isfinite(min_weight) or not 0 < min_weight <= 1:
        raise ValueError('min_weight must lie in (0,1]')
    scores = torch.as_tensor(validation_macro_f1, dtype=torch.float64, device='cpu').detach()
    if scores.ndim != 1 or not scores.numel():
        raise ValueError('Expected one validation Macro-F1 per layer')
    if not torch.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError('Validation Macro-F1 must be finite in [0,1]')
    low, high = scores.min(), scores.max()
    equal = bool(high == low)
    weights = (torch.ones_like(scores) if equal
               else ((scores - low) / (high - low)).clamp_min(min_weight)).float()
    metadata = dict(
        strategy='validation_macro_f1_minmax_with_floor',
        validation_macro_f1=scores.tolist(), min_weight=min_weight,
        all_scores_equal=equal,
        equal_score_fallback='uniform_one' if equal else None,
        layer_weights=weights.tolist(), score_split='validation',
        learnable_layer_weights=False)
    return (weights, metadata) if return_metadata else weights


class SirenHead(nn.Module):
    """Weighted selected-coordinate concatenation and two hidden ReLU layers.

    The width is configurable independently of the backbone width.  Report
    actual selected input dimension and parameter count; this constructor
    does not imply capacity matching or reproduce the paper's 14M head.
    """

    def __init__(self, selected_indices: Sequence[Sequence[int]], layer_weights,
                 hidden_size: int, num_classes: int, width: int = 128,
                 dropout: float = .1, seed: int = 42, weighting_metadata=None):
        super().__init__()
        self.hidden_size = _positive_integer(hidden_size, 'hidden_size')
        self.num_classes = _positive_integer(num_classes, 'num_classes')
        self.width = _positive_integer(width, 'width')
        if self.num_classes < 2:
            raise ValueError('At least two mutually exclusive classes are required')
        if not math.isfinite(float(dropout)) or not 0 <= dropout < 1:
            raise ValueError('dropout must lie in [0,1)')
        self.seed, self.dropout_rate = int(seed), float(dropout)
        self.selection_metadata = (selected_indices.metadata()
                                   if isinstance(selected_indices, NeuronSelection) else None)
        self.weighting_metadata = copy.deepcopy(weighting_metadata)
        selected = []
        for indices in selected_indices:
            try:
                values = [operator.index(index) if not isinstance(index, bool) else -1
                          for index in indices]
            except TypeError:
                raise ValueError('Selected coordinates must be integer indices') from None
            if not values or len(values) != len(set(values)) or any(
                    index < 0 or index >= self.hidden_size for index in values):
                raise ValueError('Every layer needs unique selected coordinates in 0..hidden_size-1')
            selected.append(values)
        self.num_layers = len(selected)
        if not self.num_layers:
            raise ValueError('At least one layer must be selected')
        weights = torch.as_tensor(layer_weights).detach().to(device='cpu', dtype=torch.float32).clone()
        if (weights.shape != (self.num_layers,) or not torch.isfinite(weights).all()
                or (weights <= 0).any() or (weights > 1).any()):
            raise ValueError('Expected one fixed weight in (0,1] per layer')
        flat_indices = [layer * self.hidden_size + index
                        for layer, indices in enumerate(selected) for index in indices]
        self.register_buffer('flat_indices', torch.tensor(flat_indices, dtype=torch.long))
        self.register_buffer('feature_layers', torch.tensor(
            [layer for layer, indices in enumerate(selected) for _ in indices], dtype=torch.long))
        self.register_buffer('layer_weights', weights)
        self.input_dim = len(flat_indices)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            self.mlp = nn.Sequential(
                nn.Linear(self.input_dim, self.width), nn.ReLU(), nn.Dropout(self.dropout_rate),
                nn.Linear(self.width, self.width), nn.ReLU(), nn.Dropout(self.dropout_rate),
                nn.Linear(self.width, self.num_classes))
            for module in self.mlp:
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                    nn.init.zeros_(module.bias)

    def aggregate(self, mean_features: torch.Tensor) -> torch.Tensor:
        _input_shape(mean_features, self.num_layers, self.hidden_size)
        with torch.autocast(device_type=mean_features.device.type, enabled=False):
            selected = mean_features.float().flatten(1).index_select(1, self.flat_indices)
            weights = self.layer_weights.index_select(0, self.feature_layers)
            return selected * weights.unsqueeze(0)

    def forward(self, mean_features: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=mean_features.device.type, enabled=False):
            return self.mlp(self.aggregate(mean_features))

    def metadata(self):
        counts = torch.bincount(self.feature_layers.cpu(), minlength=self.num_layers).tolist()
        result = dict(
            architecture='siren_weighted_sparse_concat_two_hidden_mlp_v1',
            reference_commit=REFERENCE_COMMIT, hidden_size=self.hidden_size,
            num_classes=self.num_classes, num_layers=self.num_layers,
            hidden_layers=[self.width, self.width], dropout=self.dropout_rate,
            seed=self.seed, feature='raw_valid_token_mean_per_decoder_block',
            feature_normalization='none', activation='ReLU',
            selected_input_dim=self.input_dim, selected_per_layer=counts,
            indices_zero_based=[
                (self.flat_indices[self.feature_layers == layer].cpu() % self.hidden_size).tolist()
                for layer in range(self.num_layers)],
            layer_weights=self.layer_weights.cpu().tolist(), learnable_layer_weights=False,
            all_layer_weights_equal=bool(torch.all(self.layer_weights == self.layer_weights[0])),
            output='raw_logits', objective='softmax_cross_entropy',
            selection=copy.deepcopy(self.selection_metadata),
            weighting=copy.deepcopy(self.weighting_metadata),
            trainable_parameters=sum(p.numel() for p in self.parameters() if p.requires_grad))
        return result
