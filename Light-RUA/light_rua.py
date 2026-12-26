"""Light-RUA: Hybrid Astra active supervision + pi0.5 VLA execution framework."""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import random
import urllib.request
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import Protocol


class Action(str, Enum):
    CONTINUE = "continue_vla"
    REOBSERVE = "reobserve"
    REALIGN = "realign_vla"
    PAUSE = "pause"


@dataclass(frozen=True)
class Observation:
    phase: str
    frame: str | None = None
    wrist_frame: str | None = None
    glare: bool = False
    aligned: bool = False
    visible: bool = True


@dataclass(frozen=True)
class Assessment:
    aligned: bool
    visible: bool
    confidence: float
    explanation: str


class VLAExecutor(Protocol):
    """Protocol for coupling continuous VLA action execution (e.g., pi0.5) with Light-RUA."""

    def step(self, obs: Observation, mode: str) -> dict:
        ...


class DryRunVLAExecutor:
    """Lightweight VLA execution stub for offline state-machine verification."""

    def step(self, obs: Observation, mode: str) -> dict:
        return {"executor": "pi0.5_interface", "phase": obs.phase, "mode": mode, "status": "ok"}


@dataclass
class Supervisor:
    confidence_threshold: float = 0.70
    max_rechecks: int = 2
    retries: int = 0

    def decide(self, obs: Observation, assessment: Assessment) -> Action:
        if obs.phase not in ("align", "insert"):
            self.retries = 0
            return Action.CONTINUE
        if not math.isfinite(assessment.confidence) or not (0.0 <= assessment.confidence <= 1.0):
            return Action.PAUSE
        if assessment.visible and assessment.aligned and assessment.confidence >= self.confidence_threshold:
            self.retries = 0
            return Action.CONTINUE
        if self.retries >= self.max_rechecks:
            return Action.PAUSE
        self.retries += 1
        if not assessment.visible or assessment.confidence < self.confidence_threshold:
            return Action.REOBSERVE
        return Action.REALIGN


def local_assess(obs: Observation) -> Assessment:
    """Deterministic local evaluator for offline state-machine regression testing."""
    visible = obs.visible and not obs.glare
    confidence = 0.92 if visible else 0.35
    if not visible:
        reason = "glare or occlusion detected around pin-hole interface"
    elif not obs.aligned:
        reason = "pin-hole lateral offset detected during alignment check"
    else:
        reason = "pin and hole clearly visible and aligned"
    return Assessment(aligned=obs.aligned, visible=visible, confidence=confidence, explanation=reason)


def astra_api_assess(
    obs: Observation,
    endpoint: str,
    model: str,
    token: str,
    timeout_sec: int = 15,
    max_frame_bytes: int = 8 * 1024 * 1024,
) -> Assessment:
    """HTTPS JSON vision supervision client for Astra / VLM alignment verification."""
    if not endpoint.startswith("https://"):
        raise ValueError("HTTPS endpoint required")
    if not obs.frame:
        raise ValueError("Observation frame path is required for API mode")
    frame = Path(obs.frame)
    if frame.suffix.lower() not in {".png", ".jpg", ".jpeg"} or not frame.is_file():
        raise ValueError("Camera frame must be an existing PNG or JPEG file")
    if frame.stat().st_size > max_frame_bytes:
        raise ValueError("Camera frame exceeds configured size limit")

    payload = {
        "model": model,
        "phase": obs.phase,
        "instruction": (
            "Assess visibility and alignment of the pin and hole. "
            "Return JSON with keys: aligned (bool), visible (bool), confidence (float in [0,1]), explanation (str)."
        ),
        "image_base64": base64.b64encode(frame.read_bytes()).decode("ascii"),
    }
    request = urllib.request.Request(
        endpoint,
        json.dumps(payload).encode("utf-8"),
        {"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout_sec) as response:
        body = json.loads(response.read(64 * 1024).decode("utf-8"))

    if not isinstance(body, dict) or type(body.get("aligned")) is not bool or type(body.get("visible")) is not bool:
        raise ValueError("Malformed vision assessment payload")
    conf = body.get("confidence")
    if type(conf) not in (int, float) or not (0.0 <= conf <= 1.0) or not math.isfinite(conf):
        raise ValueError("Invalid confidence value in response")
    return Assessment(
        aligned=body["aligned"],
        visible=body["visible"],
        confidence=float(conf),
        explanation=str(body.get("explanation", ""))[:500],
    )


def run(
    events: list[Observation],
    backend: str,
    seed: int,
    output: Path,
    config_path: Path | None = None,
    executor: VLAExecutor | None = None,
) -> list[dict]:
    random.seed(seed)
    cfg = {}
    if config_path and config_path.exists():
        cfg = json.loads(config_path.read_text(encoding="utf-8"))

    supervisor = Supervisor(
        confidence_threshold=float(cfg.get("confidence_threshold", 0.70)),
        max_rechecks=int(cfg.get("max_rechecks", 2)),
    )
    vla = executor or DryRunVLAExecutor()
    records: list[dict] = []

    for step_idx, obs in enumerate(events):
        try:
            if backend == "demo":
                assessment = local_assess(obs)
            else:
                assessment = astra_api_assess(
                    obs=obs,
                    endpoint=os.environ["RUA_ENDPOINT"],
                    model=os.environ["RUA_MODEL"],
                    token=os.environ["RUA_API_KEY"],
                    timeout_sec=int(cfg.get("api_timeout_sec", 15)),
                    max_frame_bytes=int(cfg.get("max_frame_bytes", 8 * 1024 * 1024)),
                )
            decision = supervisor.decide(obs, assessment)
            vla_ack = (
                vla.step(obs, mode=decision.value)
                if decision in (Action.CONTINUE, Action.REALIGN)
                else {"status": "held"}
            )
            rec = {
                "step": step_idx,
                "phase": obs.phase,
                "assessment": asdict(assessment),
                "decision": decision.value,
                "recheck_count": supervisor.retries,
                "vla_dispatch": vla_ack,
            }
        except Exception as err:
            rec = {
                "step": step_idx,
                "phase": obs.phase,
                "decision": Action.PAUSE.value,
                "recheck_count": supervisor.retries,
                "error_type": type(err).__name__,
            }
        records.append(rec)
        if rec["decision"] == Action.PAUSE.value:
            break

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"seed": seed, "backend": backend, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Light-RUA hybrid Astra + pi0.5 supervision runner")
    parser.add_argument("--backend", choices=["demo", "api"], default="demo")
    parser.add_argument("--events", type=Path, default=Path(__file__).with_name("demo_events.json"))
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("outputs") / "decision_trace.json")
    args = parser.parse_args()

    events = [Observation(**item) for item in json.loads(args.events.read_text(encoding="utf-8"))]
    trace = run(events, args.backend, args.seed, args.output, config_path=args.config)
    for row in trace:
        print(f"step={row['step']} phase={row['phase']} decision={row['decision']}")


if __name__ == "__main__":
    main()
