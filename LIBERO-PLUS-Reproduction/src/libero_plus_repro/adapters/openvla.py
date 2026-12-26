"""Adapters for OpenVLA, OpenVLA-OFT, OpenVLA-OFT_w, and OpenVLA-OFT_m."""
from __future__ import annotations
from typing import Any
import numpy as np
from .base import ActionChunk, BaseVLAAdapter, ObservationPacket


class OpenVLAAdapter(BaseVLAAdapter):
    """HuggingFace AutoModelForVision2Seq adapter for OpenVLA (7-DoF discrete action)."""

    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        super().__init__(model_key, spec, device=device, dry_run=dry_run)
        self._processor = None
        self._model = None

    def _load_backend(self, suite: str) -> None:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor

        ckpt = self.resolve_checkpoint(suite)
        self._processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
        self._model = AutoModelForVision2Seq.from_pretrained(
            ckpt,
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        ).to(self.device)
        self._model.eval()

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        import torch
        from PIL import Image

        prompt = f"In: What action should the robot take to {obs.instruction.lower()}?\nOut:"
        image = Image.fromarray(obs.agentview_rgb)
        inputs = self._processor(prompt, image).to(self.device, dtype=torch.bfloat16)
        with torch.no_grad():
            action = self._model.predict_action(**inputs, unnorm_key=obs.suite, do_sample=False)
        arr = np.asarray(action, dtype=np.float32).reshape(1, 7)
        return ActionChunk(actions=arr, metadata={"model": self.model_key, "suite": obs.suite})


class OpenVLAOFTAdapter(OpenVLAAdapter):
    """OpenVLA-OFT / OFT_w / OFT_m adapter supporting action chunking, wrist view, and proprioception."""

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        import torch
        from PIL import Image

        prompt = f"In: What action should the robot take to {obs.instruction.lower()}?\nOut:"
        images = [Image.fromarray(obs.agentview_rgb)]
        if self.use_wrist_camera and obs.wrist_rgb is not None:
            images.append(Image.fromarray(obs.wrist_rgb))
        inputs = self._processor(prompt, images if len(images) > 1 else images[0]).to(
            self.device, dtype=torch.bfloat16
        )
        kwargs: dict[str, Any] = {"unnorm_key": obs.suite, "do_sample": False}
        if self.use_proprio and obs.proprio is not None:
            kwargs["proprio"] = obs.proprio
        with torch.no_grad():
            actions = self._model.predict_action(**inputs, **kwargs)
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return ActionChunk(
            actions=arr[:, :7],
            metadata={
                "model": self.model_key,
                "suite": obs.suite,
                "use_wrist_camera": self.use_wrist_camera,
                "use_proprio": self.use_proprio,
            },
        )
