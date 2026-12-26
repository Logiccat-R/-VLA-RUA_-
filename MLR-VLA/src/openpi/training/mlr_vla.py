"""V2-specific full-parameter post-training configuration."""

import dataclasses
from pathlib import Path

from flax import nnx
import numpy as np

from openpi.models import light_aug
from openpi.models import model
from openpi.models import pi0_config
from openpi.shared import array_typing as at
from openpi.training import config
from openpi.training import optimizer

CONFIG_NAME = "pi05_v2_30k_mlr_vla"


@dataclasses.dataclass(frozen=True)
class CompleteV2Weights:
    params_path: str

    def load(self, params):
        restored = model.restore_params(self.params_path, restore_type=np.ndarray)
        at.check_pytree_equality(expected=params, got=restored, check_shapes=True, check_dtypes=False)
        import jax

        return jax.tree.map(lambda expected, actual: actual.astype(expected.dtype, copy=False), params, restored)


def build_mlr_vla_config(
    base_config: config.TrainConfig,
    checkpoint_path: Path,
    dataset_path: Path,
    assets_path: Path,
    *,
    output_dir: Path,
    exp_name: str,
    training: dict,
    lighting: light_aug.LightingAugConfig,
    resume: bool = False,
    smoke_steps: int | None = None,
) -> config.TrainConfig:
    if not isinstance(base_config.model, pi0_config.Pi0Config) or not base_config.model.pi05:
        raise ValueError("V2_CONFIG_NAME must identify the original JAX Pi0.5 TrainConfig")
    if any("lora" in variant or variant == "dummy" for variant in (
        base_config.model.paligemma_variant, base_config.model.action_expert_variant,
    )):
        raise ValueError("V2 must use full, non-dummy model variants. LoRA conversion requires separate work.")
    factory = base_config.data
    asset_id = factory.assets.asset_id or factory.repo_id
    if not isinstance(factory.repo_id, str) or not factory.repo_id or factory.repo_id == "fake":
        raise ValueError("V2 TrainConfig must identify a real LeRobot dataset")
    if not isinstance(asset_id, str) or not asset_id or Path(asset_id).is_absolute() or ".." in Path(asset_id).parts:
        raise ValueError("V2 normalization asset ID must be a relative path")
    norm_file = assets_path / asset_id / "norm_stats.json"
    if not norm_file.is_file():
        raise FileNotFoundError(f"V2 normalization file missing: {norm_file}")
    # Bind the original V2 factory to the local files while preserving all its transforms.
    factory = dataclasses.replace(
        factory,
        assets=dataclasses.replace(factory.assets, assets_dir=str(assets_path), asset_id=asset_id),
        base_config=dataclasses.replace(factory.base_config or config.DataConfig(), dataset_root=str(dataset_path)),
    )
    model_config = dataclasses.replace(base_config.model, dtype="bfloat16", lighting_aug=lighting)
    data = factory.create(assets_path, model_config)
    if data.repo_id != factory.repo_id or data.dataset_root != str(dataset_path) or data.rlds_data_dir is not None:
        raise ValueError("V2 factory did not propagate the exact local LeRobot root. See SERVER_MIGRATION.md.")
    if not data.norm_stats or data.asset_id != asset_id:
        raise ValueError("V2 assets failed to load under the inherited asset ID")
    for name in ("state", "actions"):
        if name not in data.norm_stats:
            raise ValueError(f"V2 normalization is missing {name}")
        stats = data.norm_stats[name]
        fields = (stats.mean, stats.std, stats.q01, stats.q99) if data.use_quantile_norm else (stats.mean, stats.std)
        if any(value is None or np.asarray(value).ndim != 1 or not np.isfinite(value).all() for value in fields):
            raise ValueError(f"V2 normalization contains missing or invalid {name} statistics")
        if len({len(value) for value in fields}) != 1:
            raise ValueError(f"V2 normalization dimensions disagree for {name}")
    return dataclasses.replace(
        base_config,
        name=CONFIG_NAME,
        exp_name=exp_name,
        model=model_config,
        data=factory,
        weight_loader=CompleteV2Weights(str(checkpoint_path / "params")),
        pytorch_weight_path=None,
        freeze_filter=nnx.Nothing(),
        lr_schedule=optimizer.CosineDecaySchedule(
            warmup_steps=training["warmup_steps"], peak_lr=training["peak_lr"],
            decay_steps=training["steps"], decay_lr=training["final_lr"],
        ),
        optimizer=optimizer.AdamW(
            b1=training["adam_betas"][0], b2=training["adam_betas"][1], eps=training["adam_epsilon"],
            weight_decay=training["weight_decay"], clip_gradient_norm=training["gradient_clip"],
        ),
        checkpoint_base_dir=str(output_dir / "checkpoints"),
        batch_size=training["batch_size"],
        num_train_steps=smoke_steps or training["steps"],
        fsdp_devices=training["fsdp_devices"],
        seed=training["seed"],
        log_interval=min(10, training["log_interval"]) if smoke_steps else training["log_interval"],
        save_interval=training["save_interval"],
        keep_period=training["keep_period"],
        resume=resume,
        overwrite=False,
        wandb_enabled=False,
        checkpoint_by_completed_steps=True,
        stop_on_nonfinite=True,
    )
