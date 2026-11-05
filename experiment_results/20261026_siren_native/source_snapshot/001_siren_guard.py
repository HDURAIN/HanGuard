from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, asdict
from typing import List, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModelForCausalLM, AutoTokenizer


_CHAT_ARTIFACT_PATTERN = re.compile(
    r"<\|im_start\|>|<\|im_end\|>|<\|im_sep\|>"
    r"|<\|system\|>|<\|user\|>|<\|assistant\|>"
    r"|<\|begin_of_text\|>|<\|end_of_text\|>"
    r"|<\|start_header_id\|>|<\|end_header_id\|>|<\|eot_id\|>"
    r"|<\|endoftext\|>|<\|fim_prefix\|>|<\|fim_suffix\|>|<\|fim_middle\|>"
    r"|<<SYS>>|<</SYS>>|\[INST\]|\[/INST\]"
    r"|<s>|</s>|<\|s\|>|<\|/s\|>"
)

_WHITESPACE_HORIZONTAL = re.compile(r"[ \t]+")
_WHITESPACE_NEWLINES = re.compile(r"\n{3,}")


def _to_raw_text(text: str) -> str:
    if not text:
        return ""
    cleaned = _CHAT_ARTIFACT_PATTERN.sub(" ", text)
    cleaned = _WHITESPACE_HORIZONTAL.sub(" ", cleaned)
    cleaned = _WHITESPACE_NEWLINES.sub("\n\n", cleaned)
    return cleaned.strip()


def _join_prompt_response(prompt: Optional[str], response: Optional[str]) -> str:
    parts = [p for p in (prompt, response) if p is not None and p != ""]
    return "\n".join(parts)


@dataclass
class ScoreResult:
    score: float
    is_harmful: bool
    threshold: float

    def to_dict(self) -> dict:
        return asdict(self)


class _AdaptiveMLPClassifier(nn.Module):
    def __init__(self, input_dim: int, layer_dims: Sequence[int],
                 dropout_rates: Sequence[float], num_classes: int = 2):
        super().__init__()
        layers: List[nn.Module] = []
        prev_dim = input_dim
        for hidden_dim, dropout in zip(layer_dims, dropout_rates):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class SirenGuard:
    def __init__(
        self,
        config: dict,
        mlp: _AdaptiveMLPClassifier,
        backbone: nn.Module,
        tokenizer,
        device: torch.device,
        dtype: torch.dtype,
    ):
        self._config = config
        self._device = device
        self._dtype = dtype

        self._backbone = backbone
        self._backbone.eval()
        for p in self._backbone.parameters():
            p.requires_grad_(False)

        self._tokenizer = tokenizer
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        self._mlp = mlp.to(device).eval()
        for p in self._mlp.parameters():
            p.requires_grad_(False)

        sm = config["siren_module"]
        self._pooling_type: str = sm["pooling_type"]
        if self._pooling_type not in ("residual_mean", "mlp_mean"):
            raise NotImplementedError(
                f"Unsupported pooling_type={self._pooling_type!r}. "
                f"Supported: 'residual_mean', 'mlp_mean'."
            )

        self._selected_layers: List[int] = sorted(int(l) for l in sm["selected_layers"])
        self._layer_weights = {int(k): float(v) for k, v in sm["layer_weights"].items()}

        self._selected_neurons: dict[int, torch.Tensor] = {}
        for key, idxs in sm["selected_neurons_dict"].items():
            layer_idx = int(key.split("_")[0].replace("layer", ""))
            self._selected_neurons[layer_idx] = torch.as_tensor(
                idxs, dtype=torch.long, device=device
            )

        self._max_length = int(config["inference"]["max_length"])
        self._default_threshold = float(config["inference"]["default_threshold"])

        self._mlp_outputs: dict = {}
        self._hook_handles: List = []
        if self._pooling_type == "mlp_mean":
            self._register_mlp_hooks()

    def _register_mlp_hooks(self) -> None:
        try:
            layer_modules = self._backbone.model.layers
        except AttributeError as e:
            raise RuntimeError(
                "mlp_mean pooling requires backbone exposing `model.layers[i].mlp`; "
                "got an architecture that does not match this convention."
            ) from e
        for layer_idx in self._selected_layers:
            mlp_module = layer_modules[layer_idx].mlp
            handle = mlp_module.register_forward_hook(self._make_mlp_hook(layer_idx))
            self._hook_handles.append(handle)

    def _make_mlp_hook(self, layer_idx: int):
        def hook(_module, _input, output):
            if isinstance(output, tuple):
                output = output[0]
            self._mlp_outputs[layer_idx] = output.detach()
        return hook

    def close(self) -> None:
        for h in self._hook_handles:
            try:
                h.remove()
            except Exception:
                pass
        self._hook_handles = []
        self._mlp_outputs.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @property
    def default_threshold(self) -> float:
        return self._default_threshold

    @property
    def base_model_id(self) -> str:
        return self._config["base_model"]["model_id"]

    @property
    def device(self) -> torch.device:
        return self._device

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.bfloat16,
        cache_dir: Optional[str] = None,
        trust_remote_code: bool = True,
    ) -> "SirenGuard":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)

        config_path, weights_path = _resolve_artifact_paths(repo_id_or_path, cache_dir)

        with open(config_path, "r") as f:
            config = json.load(f)

        task = config.get("task", "content")
        if task != "content":
            raise ValueError(
                f"{repo_id_or_path} is a {task!r} artifact, not a content one. "
                f"Load it with AgentSirenGuard instead."
            )

        base = config["base_model"]
        revision = base.get("revision") or None

        backbone = AutoModelForCausalLM.from_pretrained(
            base["model_id"],
            revision=revision,
            torch_dtype=dtype,
            trust_remote_code=trust_remote_code,
            cache_dir=cache_dir,
        ).to(device)

        tokenizer = AutoTokenizer.from_pretrained(
            base["model_id"],
            revision=revision,
            trust_remote_code=trust_remote_code,
            cache_dir=cache_dir,
        )

        mlp_arch = config["mlp"]
        mlp = _AdaptiveMLPClassifier(
            input_dim=mlp_arch["input_dim"],
            layer_dims=mlp_arch["layer_dims"],
            dropout_rates=mlp_arch["dropout_rates"],
            num_classes=mlp_arch.get("num_classes", 2),
        )
        state_dict = load_safetensors(weights_path, device="cpu")
        missing, unexpected = mlp.load_state_dict(state_dict, strict=True)
        if missing or unexpected:
            raise RuntimeError(
                f"SIREN MLP load failed. missing={missing} unexpected={unexpected}"
            )

        return cls(
            config=config,
            mlp=mlp,
            backbone=backbone,
            tokenizer=tokenizer,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def score(
        self,
        text: Optional[str] = None,
        *,
        prompt: Optional[str] = None,
        response: Optional[str] = None,
        threshold: Optional[float] = None,
    ) -> ScoreResult:
        if text is not None and (prompt is not None or response is not None):
            raise ValueError("Pass either `text` or `prompt`/`response`, not both.")
        if text is None:
            if prompt is None and response is None:
                raise ValueError("Provide `text`, or at least one of `prompt`/`response`.")
            text = _join_prompt_response(prompt, response)
        thr = self._default_threshold if threshold is None else float(threshold)
        return self._score_texts([text], thr)[0]

    @torch.no_grad()
    def score_batch(
        self,
        texts: Sequence[str],
        threshold: Optional[float] = None,
    ) -> List[ScoreResult]:
        thr = self._default_threshold if threshold is None else float(threshold)
        return self._score_texts(list(texts), thr)

    @torch.no_grad()
    def score_streaming(
        self,
        response_so_far: str,
        threshold: Optional[float] = None,
    ) -> ScoreResult:
        thr = self._default_threshold if threshold is None else float(threshold)
        return self._score_texts([response_so_far], thr)[0]

    def __call__(self, *args, **kwargs) -> ScoreResult:
        return self.score(*args, **kwargs)

    def _score_texts(self, texts: List[str], threshold: float) -> List[ScoreResult]:
        if not texts:
            return []
        z = self._aggregate_features(texts)
        mlp_dtype = next(self._mlp.parameters()).dtype
        if z.dtype != mlp_dtype:
            z = z.to(mlp_dtype)
        logits = self._mlp(z)
        probs = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().tolist()
        return [
            ScoreResult(score=float(p), is_harmful=(float(p) >= threshold), threshold=threshold)
            for p in probs
        ]

    def _aggregate_features(self, texts: List[str]) -> torch.Tensor:
        cleaned = [_to_raw_text(t) if t else " " for t in texts]
        cleaned = [t if t else " " for t in cleaned]

        enc = self._tokenizer(
            cleaned,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_length,
            padding=True,
        )
        input_ids = enc["input_ids"].to(self._device)
        attention_mask = enc["attention_mask"].to(self._device)

        need_residual = self._pooling_type == "residual_mean"
        if not need_residual:
            self._mlp_outputs.clear()

        out = self._backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=need_residual,
            use_cache=False,
            return_dict=True,
        )

        per_layer: dict = {}
        if need_residual:
            hidden_states = out.hidden_states
            for layer_idx in self._selected_layers:
                per_layer[layer_idx] = hidden_states[layer_idx + 1]
            ref_dtype = hidden_states[0].dtype
        else:
            for layer_idx in self._selected_layers:
                if layer_idx not in self._mlp_outputs:
                    raise RuntimeError(
                        f"mlp_mean: no MLP output captured for layer {layer_idx}; "
                        f"hooks may not have fired."
                    )
                per_layer[layer_idx] = self._mlp_outputs[layer_idx]
            ref_dtype = next(iter(per_layer.values())).dtype

        mask = attention_mask.unsqueeze(-1).to(ref_dtype)
        valid_lens = attention_mask.sum(dim=1).clamp(min=1).to(ref_dtype).unsqueeze(-1)

        feats = []
        for layer_idx in self._selected_layers:
            h = per_layer[layer_idx]
            pooled = (h * mask).sum(dim=1) / valid_lens
            sel = self._selected_neurons[layer_idx]
            pooled = pooled.index_select(dim=1, index=sel)
            weight = self._layer_weights.get(layer_idx, 1.0)
            feats.append(pooled.to(torch.float32) * weight)

        z = torch.cat(feats, dim=1)
        return z


def _resolve_artifact_paths(repo_id_or_path: str, cache_dir: Optional[str]):
    if os.path.isdir(repo_id_or_path):
        config_path = os.path.join(repo_id_or_path, "siren_config.json")
        weights_path = os.path.join(repo_id_or_path, "siren.safetensors")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"siren_config.json not found in {repo_id_or_path}")
        if not os.path.isfile(weights_path):
            raise FileNotFoundError(f"siren.safetensors not found in {repo_id_or_path}")
        return config_path, weights_path

    from huggingface_hub import hf_hub_download

    config_path = hf_hub_download(
        repo_id=repo_id_or_path,
        filename="siren_config.json",
        cache_dir=cache_dir,
    )
    weights_path = hf_hub_download(
        repo_id=repo_id_or_path,
        filename="siren.safetensors",
        cache_dir=cache_dir,
    )
    return config_path, weights_path
