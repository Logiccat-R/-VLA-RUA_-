"""WebSocket policy-server adapter for OpenPI models (pi0, pi0-FAST, pi0.5)."""
from __future__ import annotations
import os
from typing import Any
import numpy as np
from .base import ActionChunk, BaseVLAAdapter, ObservationPacket


class OpenPIAdapter(BaseVLAAdapter):
    """Connects to an OpenPI policy server (scripts/serve_policy.py) via openpi_client."""

    def __init__(self, model_key: str, spec: dict[str, Any], device: str = "cuda", dry_run: bool = False):
        super().__init__(model_key, spec, device=device, dry_run=dry_run)
        self.host = os.environ.get("OPENPI_POLICY_HOST", "127.0.0.1")
        self.port = int(os.environ.get("OPENPI_POLICY_PORT", "8000"))
        self._client = None

    def _load_backend(self, suite: str) -> None:
        from openpi_client import websocket_client_policy

        self._client = websocket_client_policy.WebsocketClientPolicy(host=self.host, port=self.port)

    def _predict_backend(self, obs: ObservationPacket) -> ActionChunk:
        payload: dict[str, Any] = {
            "observation/image": obs.agentview_rgb,
            "prompt": obs.instruction,
        }
        if obs.wrist_rgb is not None:
            payload["observation/wrist_image"] = obs.wrist_rgb
        if obs.proprio is not None:
            payload["observation/state"] = obs.proprio
        response = self._client.infer(payload)
        actions = np.asarray(response["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions.reshape(1, -1)
        return ActionChunk(
            actions=actions[:, :7],
            metadata={"model": self.model_key, "policy_config": self.spec.get("policy_config")},
        )
