"""Adapter for WorldVLA (alibaba-damo-academy/WorldVLA) on LIBERO-Plus."""
from __future__ import annotations
import numpy as np
from .base import ActionChunk, BaseVLAAdapter, ObservationPacket


class WorldVLAAdapter(BaseVLAAdapter):
    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        super().__init__(model_key, spec, device=device, dry_run=dry_run)
        self._model = None

    def _load_backend(self, suite: str) -> None:
        from transformers import AutoModelForCausalLM

        ckpt = self.resolve_checkpoint(suite)
        self._model = AutoModelForCausalLM.from_pretrained(ckpt, trust_remote_code=True).to(self.device)
        self._model.eval()

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        from PIL import Image

        action = self._model.predict_action(
            image=Image.fromarray(obs.agentview_rgb),
            instruction=obs.instruction,
            suite=obs.suite,
        )
        arr = np.asarray(action, dtype=np.float32).reshape(-1, 7)
        return ActionChunk(actions=arr, metadata={"model": self.model_key, "suite": obs.suite})
