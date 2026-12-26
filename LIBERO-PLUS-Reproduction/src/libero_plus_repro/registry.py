"""Model registry mapping all 10 LIBERO-Plus models and pi0.5 to their adapters."""
from __future__ import annotations
from typing import Type
from .adapters import (
    BaseVLAAdapter,
    NORAAdapter,
    OpenPIAdapter,
    OpenVLAAdapter,
    OpenVLAOFTAdapter,
    RIPTVLAAdapter,
    UniVLAAdapter,
    WorldVLAAdapter,
)
from .config import load_models_config

MODEL_REGISTRY: dict[str, Type[BaseVLAAdapter]] = {
    "openvla": OpenVLAAdapter,
    "openvla_oft": OpenVLAOFTAdapter,
    "openvla_oft_w": OpenVLAOFTAdapter,
    "openvla_oft_m": OpenVLAOFTAdapter,
    "openpi": OpenPIAdapter,
    "nora": NORAAdapter,
    "worldvla": WorldVLAAdapter,
    "univla": UniVLAAdapter,
    "ript_vla": RIPTVLAAdapter,
}


def list_registered_models() -> list[str]:
    return list(load_models_config().keys())


def create_adapter(model_key: str, device: str = "cuda", dry_run: bool = False) -> BaseVLAAdapter:
    models = load_models_config()
    if model_key not in models:
        raise KeyError(f"Unknown model_key={model_key!r}. Available: {sorted(models.keys())}")
    spec = models[model_key]
    adapter_name = spec["adapter"]
    if adapter_name not in MODEL_REGISTRY:
        raise KeyError(f"Unsupported adapter={adapter_name!r} for model {model_key!r}")
    cls = MODEL_REGISTRY[adapter_name]
    return cls(model_key=model_key, spec=spec, device=device, dry_run=dry_run)
