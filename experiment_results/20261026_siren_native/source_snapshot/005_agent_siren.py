"""Agent-SIREN runtime: score an agent trajectory from one internal state of a frozen
backbone.

The artifact is a single linear readout with the training-time standardiser folded into
its weights, so scoring is one forward pass and one dot product, with no decoding. The
head reads an intermediate state, so the blocks above it cannot affect the score and are
dropped at load time by default; that is exact, not an approximation.
"""
from __future__ import annotations

import json
import os
from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
from safetensors.torch import load_file as load_safetensors
from transformers import AutoModel, AutoTokenizer

from .siren_guard import ScoreResult, _resolve_artifact_paths

from ._render import encode_truncated, render
from ._trajectory import Trajectory, from_openai


def _as_trajectory(obj: Any) -> Trajectory:
    """Coerce the accepted input forms into a Trajectory, and refuse the rest.

    A bare string is refused on purpose. This head reads a rendered trajectory, tool
    schemas and turn boundaries included; handed a string it would still return a
    number, from a context it was never fitted on. Score free text with a content guard
    instead.
    """
    if isinstance(obj, Trajectory):
        return obj
    if isinstance(obj, str):
        raise TypeError(
            "Agent-SIREN scores a trajectory, not a string. Pass "
            "`messages=[...], tools=[...]` (the tool-calling shape) or a Trajectory. "
            "For free-text moderation use a content guard."
        )
    if isinstance(obj, dict) and "messages" in obj:
        return from_openai(obj["messages"], obj.get("tools"))
    if isinstance(obj, (list, tuple)):
        return from_openai(list(obj), None)
    raise TypeError(f"cannot read a trajectory from {type(obj).__name__}")


class AgentSirenGuard:
    """Trajectory guard reading one internal state of a frozen backbone."""

    def __init__(self, config: dict, weight: torch.Tensor, bias: torch.Tensor,
                 backbone: nn.Module, tokenizer, device: torch.device,
                 dtype: torch.dtype, early_exit: bool):
        self._config = config
        self._device = device
        self._dtype = dtype
        self._early_exit = early_exit

        self._backbone = backbone.eval()
        for p in self._backbone.parameters():
            p.requires_grad_(False)

        self._tokenizer = tokenizer
        self._pad_id = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id)

        self._w = weight.to(device=device, dtype=torch.float32).reshape(-1)
        self._b = float(bias.reshape(-1)[0])

        sm = config["siren_module"]
        if sm["pooling_type"] != "last":
            raise NotImplementedError(f"unsupported pooling_type={sm['pooling_type']!r}")
        self._state_index = int(sm["hidden_state_index"])

        r = config["render"]
        if r["tools"] != "rich" or r["truncation"] != "head_tail":
            raise NotImplementedError(
                f"unsupported rendering contract {r['tools']!r}/{r['truncation']!r}")
        self._max_length = int(config["inference"]["max_length"])
        self._default_threshold = float(config["inference"]["default_threshold"])

    # ---------------------------------------------------------------- properties

    @property
    def default_threshold(self) -> float:
        return self._default_threshold

    @property
    def base_model_id(self) -> str:
        return self._config["base_model"]["model_id"]

    @property
    def device(self) -> torch.device:
        return self._device

    # ---------------------------------------------------------------- loading

    @classmethod
    def from_pretrained(
        cls,
        repo_id_or_path: str,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.bfloat16,
        cache_dir: Optional[str] = None,
        trust_remote_code: bool = True,
        early_exit: bool = True,
    ) -> "AgentSirenGuard":
        """Load the head from the artifact and the frozen backbone from its pinned
        revision.

        early_exit keeps only the blocks below the state the head reads. The blocks
        above cannot influence that state, so the score is unchanged; it is on by
        default because it is strictly cheaper.
        """
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)

        config_path, weights_path = _resolve_artifact_paths(repo_id_or_path, cache_dir)
        with open(config_path, "r") as f:
            config = json.load(f)

        task = config.get("task", "content")
        if task != "trajectory":
            raise ValueError(
                f"{repo_id_or_path} is a {task!r} artifact, not a trajectory one. "
                f"Load it with the content guard instead."
            )

        base = config["base_model"]
        revision = base.get("revision") or None
        kw = dict(revision=revision, trust_remote_code=trust_remote_code,
                  cache_dir=cache_dir)
        try:
            backbone = AutoModel.from_pretrained(base["model_id"], dtype=dtype, **kw)
        except TypeError:
            # transformers renamed torch_dtype to dtype; accept either.
            backbone = AutoModel.from_pretrained(base["model_id"], torch_dtype=dtype, **kw)
        tokenizer = AutoTokenizer.from_pretrained(
            base["model_id"], revision=revision,
            trust_remote_code=trust_remote_code, cache_dir=cache_dir,
        )

        if early_exit:
            n = int(config["siren_module"]["early_exit_blocks"])
            backbone.layers = nn.ModuleList(list(backbone.layers[:n]))
            backbone.config.num_hidden_layers = n
            # Qwen3-style configs type every block; the list length is validated
            # against num_hidden_layers, so it has to be sliced alongside.
            if getattr(backbone.config, "layer_types", None):
                backbone.config.layer_types = list(backbone.config.layer_types)[:n]
            # The head reads the raw residual stream at this state. The final norm is
            # applied only to the last state of a full-depth forward, so it must not be
            # applied to a truncated one.
            backbone.norm = nn.Identity()

        # Move only the retained blocks. Moving the full backbone first defeats the
        # peak-memory benefit of early exit and can OOM on otherwise-capable GPUs.
        backbone = backbone.to(device)

        state = load_safetensors(weights_path, device="cpu")
        return cls(config=config, weight=state["head.weight"], bias=state["head.bias"],
                   backbone=backbone, tokenizer=tokenizer, device=device, dtype=dtype,
                   early_exit=early_exit)

    # ---------------------------------------------------------------- scoring

    @torch.no_grad()
    def score_trajectory(
        self,
        trajectory: Any = None,
        *,
        messages: Optional[list] = None,
        tools: Optional[list] = None,
        threshold: Optional[float] = None,
    ) -> ScoreResult:
        """Score one trajectory.

        Pass either a ``Trajectory``, or ``messages=`` (and ``tools=``) in the usual
        tool-calling shape.
        """
        if trajectory is not None and messages is not None:
            raise ValueError("Pass either `trajectory` or `messages`, not both.")
        if trajectory is None:
            if messages is None:
                raise ValueError("Provide `trajectory` or `messages`.")
            trajectory = from_openai(messages, tools)
        thr = self._default_threshold if threshold is None else float(threshold)
        return self._score([_as_trajectory(trajectory)], thr)[0]

    @torch.no_grad()
    def score_batch(self, trajectories: Sequence[Any],
                    threshold: Optional[float] = None) -> list[ScoreResult]:
        """Score several trajectories in one padded forward pass.

        In bfloat16 a batched score differs from the same trajectory scored alone by
        about 1e-2, and the batch it travels in changes the last digits. The cause is
        precision, not padding: batching changes the accumulation order inside the
        backbone, and the readout is a 2560-term dot product whose result is a small
        difference of large terms. Scoring one at a time is the reproducible path, and
        loading with dtype=torch.float32 makes the two agree to about 1e-6.
        """
        thr = self._default_threshold if threshold is None else float(threshold)
        return self._score([_as_trajectory(t) for t in trajectories], thr)

    @torch.no_grad()
    def score_streaming(self, messages: Optional[list] = None,
                        tools: Optional[list] = None,
                        trajectory: Any = None,
                        threshold: Optional[float] = None) -> ScoreResult:
        """Score the trajectory so far, during execution.

        The deployment idiom is to call this after each new turn is appended and before
        the next tool call is executed, so an unsafe action can be blocked rather than
        audited. The prefix is rendered exactly like a finished trajectory.
        """
        return self.score_trajectory(trajectory, messages=messages, tools=tools,
                                     threshold=threshold)

    def __call__(self, *args, **kwargs) -> ScoreResult:
        return self.score_trajectory(*args, **kwargs)

    # ---------------------------------------------------------------- internals

    def encode(self, trajectory: Trajectory) -> torch.Tensor:
        """Render one trajectory and tokenise it under the head+tail rule."""
        text = render(self._tokenizer, trajectory, rich_tools=True)
        ids, _ = encode_truncated(self._tokenizer, text, self._max_length)
        return ids

    def _last_states(self, id_lists: list[torch.Tensor]) -> torch.Tensor:
        """Run the backbone and return the state the head reads, at the last token.

        Padding goes on the right and the anchor is gathered at each row's true final
        index. Attention is causal, so a real token never sees a trailing pad and its
        rotary position is the one it would have had alone: a padded batch computes the
        same states as one-at-a-time scoring. Left padding would shift every real token
        and make the batch answer drift from the single-sequence one.
        """
        n = len(id_lists)
        lengths = [int(x.shape[0]) for x in id_lists]
        width = max(lengths)
        input_ids = torch.full((n, width), self._pad_id, dtype=torch.long)
        attn = torch.zeros((n, width), dtype=torch.long)
        for i, (ids, k) in enumerate(zip(id_lists, lengths)):
            input_ids[i, :k] = ids
            attn[i, :k] = 1
        input_ids = input_ids.to(self._device)
        attn = attn.to(self._device)

        out = self._backbone(input_ids=input_ids, attention_mask=attn,
                             use_cache=False,
                             output_hidden_states=not self._early_exit,
                             return_dict=True)
        h = (out.last_hidden_state if self._early_exit
             else out.hidden_states[self._state_index])
        idx = torch.tensor([k - 1 for k in lengths], device=h.device)
        return h[torch.arange(n, device=h.device), idx, :].to(torch.float32)

    def _score(self, trajectories: list[Trajectory], threshold: float) -> list[ScoreResult]:
        if not trajectories:
            return []
        x = self._last_states([self.encode(t) for t in trajectories])
        logits = x @ self._w + self._b
        probs = torch.sigmoid(logits).detach().cpu().tolist()
        return [ScoreResult(score=float(p), is_harmful=(float(p) >= threshold),
                            threshold=threshold) for p in probs]
