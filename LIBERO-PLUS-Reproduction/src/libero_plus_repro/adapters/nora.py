"""Adapter for NORA (declare-lab/nora) on LIBERO-Plus."""
from __future__ import annotations
import numpy as np
from .base import ActionChunk, BaseVLAAdapter, ObservationPacket


class NORAAdapter(BaseVLAAdapter):
    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        super().__init__(model_key, spec, device=device, dry_run=dry_run)
        self._policy = None

    def _load_backend(self, suite: str) -> None:
        from inference.nora import Nora  # from https://github.com/declare-lab/nora

        ckpt = self.resolve_checkpoint(suite)
        self._policy = Nora(model_path=ckpt, device=self.device)

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        from PIL import Image

        action = self._policy.inference(
            image=Image.fromarray(obs.agentview_rgb),
            instruction=obs.instruction,
            unnorm_key=obs.suite,
        )
        arr = np.asarray(action, dtype=np.float32).reshape(-1, 7)
        return ActionChunk(actions=arr, metadata={"model": self.model_key, "suite": obs.suite})
