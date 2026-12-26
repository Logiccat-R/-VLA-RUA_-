"""Adapter for RIPT-VLA (Ariostgx/ript-vla, OpenVLA-OFT + RIPT LoRA) on LIBERO-Plus."""
from __future__ import annotations
import os
import numpy as np
from .base import ActionChunk, BaseVLAAdapter, ObservationPacket


class RIPTVLAAdapter(BaseVLAAdapter):
    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        super().__init__(model_key, spec, device=device, dry_run=dry_run)
        self._runner = None

    def _load_backend(self, suite: str) -> None:
        from ript.algos.policy_wrappers import OpenVLAOFTRIPTPolicy  # Ariostgx/ript-vla

        base_ckpt = os.environ.get("RIPT_BASE_CKPT", f"moojink/openvla-7b-oft-finetuned-{suite.replace('_', '-')}")
        lora_ckpt = os.environ.get("RIPT_LORA_CKPT", self.resolve_checkpoint(suite))
        self._runner = OpenVLAOFTRIPTPolicy(
            base_checkpoint=base_ckpt,
            lora_checkpoint=lora_ckpt,
            device=self.device,
        )

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        actions = self._runner.predict_action(
            agentview_rgb=obs.agentview_rgb,
            wrist_rgb=obs.wrist_rgb,
            proprio=obs.proprio,
            instruction=obs.instruction,
            unnorm_key=obs.suite,
        )
        arr = np.asarray(actions, dtype=np.float32).reshape(-1, 7)
        return ActionChunk(actions=arr, metadata={"model": self.model_key, "suite": obs.suite})
