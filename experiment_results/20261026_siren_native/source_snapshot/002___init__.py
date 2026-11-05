__version__ = "0.2.0"

import json

from .siren_guard import SirenGuard, ScoreResult, _resolve_artifact_paths
from .agent_siren import AgentSirenGuard
from ._trajectory import Trajectory, Turn, from_openai


def load_guard(repo_id_or_path: str, **kwargs):
    """Load whichever guard the artifact declares.

    Content artifacts return a SirenGuard and score text; trajectory artifacts return
    an AgentSirenGuard and score tool-calling trajectories. The two read different
    contexts, so each class refuses the other's artifact rather than scoring it.
    """
    config_path, _ = _resolve_artifact_paths(repo_id_or_path,
                                             kwargs.get("cache_dir"))
    with open(config_path, "r") as f:
        task = json.load(f).get("task", "content")
    cls = AgentSirenGuard if task == "trajectory" else SirenGuard
    return cls.from_pretrained(repo_id_or_path, **kwargs)


__all__ = ["SirenGuard", "AgentSirenGuard", "ScoreResult", "load_guard",
           "Trajectory", "Turn", "from_openai", "__version__"]
