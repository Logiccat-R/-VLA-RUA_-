"""Unified inference adapter interface for LIBERO-Plus VLA models."""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
import numpy as np


@dataclass(frozen=True)
class ObservationPacket:
    agentview_rgb: np.ndarray
    instruction: str
    wrist_rgb: np.ndarray | None = None
    proprio: np.ndarray | None = None
    suite: str = "libero_spatial"
    condition: str = "Original"


@dataclass(frozen=True)
class ActionChunk:
    actions: np.ndarray  # shape: (chunk_size, 7)
    metadata: dict[str, Any] = field(default_factory=dict)


class BaseVLAAdapter(ABC):
    """Abstract base class for all 10 LIBERO-Plus models and pi0.5."""

    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        self.model_key = model_key
        self.spec = spec
        self.device = device
        self.dry_run = dry_run
        self.action_chunk_size = int(spec.get("action_chunk_size", 1))
        self.use_wrist_camera = bool(spec.get("use_wrist_camera", False))
        self.use_proprio = bool(spec.get("use_proprio", False))
        self._loaded = False

    def resolve_checkpoint(self, suite: str) -> str:
        ckpts = self.spec.get("checkpoints", {})
        return ckpts.get(suite) or ckpts.get("default") or ""

    def load(self, suite: str) -> None:
        if self.dry_run:
            self._loaded = True
            return
        self._load_backend(suite)
        self._loaded = True

    def reset(self) -> None:
        """Reset internal recurrent or action-chunk buffers before a new episode."""
        return None

    def predict(self, obs: ObservationPacket, rng: np.random.Generator | None = None) -> ActionChunk:
        if not self._loaded:
            self.load(obs.suite)
        if self.dry_run:
            generator = rng or np.random.default_rng(7)
            actions = generator.uniform(-0.05, 0.05, size=(self.action_chunk_size, 7)).astype(np.float32)
            actions[:, -1] = np.where(actions[:, -1] >= 0, 1.0, -1.0)
            return ActionChunk(
                actions=actions,
                metadata={
                    "model": self.model_key,
                    "checkpoint": self.resolve_checkpoint(obs.suite),
                    "mode": "dry_run",
                },
            )
        return self._predict_backend(obs)

    @abstractmethod
    def _load_backend(self, suite: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        raise NotImplementedError
