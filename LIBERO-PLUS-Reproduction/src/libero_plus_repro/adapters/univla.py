"""Adapter for UniVLA (OpenDriveLab/UniVLA) latent-action policy on LIBERO-Plus."""
from __future__ import annotations
import numpy as np
from .base import ActionChunk, BaseVLAAdapter, ObservationPacket


class UniVLAAdapter(BaseVLAAdapter):
    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        super().__init__(model_key, spec, device=device, dry_run=dry_run)
        self._policy = None

    def _load_backend(self, suite: str) -> None:
        from experiments.robot.libero.univla_policy import UniVLAPolicy  # OpenDriveLab/UniVLA

        ckpt = self.resolve_checkpoint(suite)
        self._policy = UniVLAPolicy(pretrained_checkpoint=ckpt, device=self.device)

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        actions = self._policy.predict_action_chunk(
            image=obs.agentview_rgb,
            instruction=obs.instruction,
            unnorm_key=obs.suite,
        )
        arr = np.asarray(actions, dtype=np.float32).reshape(-1, 7)
        return ActionChunk(actions=arr, metadata={"model": self.model_key, "suite": obs.suite})
