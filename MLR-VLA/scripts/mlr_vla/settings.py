"""Load and validate local paths and reproducible MLR-VLA settings."""

import dataclasses
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "configs" / "mlr_vla"
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")


def read_yaml(path):
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return data


def read_env(path=None):
    if path is None:
        path = os.environ.get("MLR_ENV_FILE") or CONFIG_DIR / "server.env"
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Copy configs/mlr_vla/server.env.example and fill the paths.")
    values = {}
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if not separator or not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            raise ValueError(f"{path}:{number}: expected NAME=value")
        if key in values:
            raise ValueError(f"{path}:{number}: repeated setting {key}")
        # Bash quoting for paths, with no command execution or variable expansion.
        fields = shlex.split(value, comments=True)
        if len(fields) > 1:
            raise ValueError(f"{path}:{number}: quote values containing spaces")
        values[key] = fields[0] if fields else ""
    return values


def _required(values, name):
    if not values.get(name):
        raise ValueError(f"Set {name} in server.env")
    return values[name]


def existing_dir(value, name):
    path = Path(value).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{name} directory not found: {path}")
    return path


def checkpoint_dir(value):
    path = existing_dir(value, "checkpoint")
    if not (path / "params").is_dir() or not any((path / "params").iterdir()):
        raise FileNotFoundError(f"Checkpoint must contain nonempty params/: {path}")
    if (path / "model.safetensors").exists():
        raise ValueError(f"Expected a JAX checkpoint, found model.safetensors: {path}")
    return path


def dataset_dir(value):
    path = existing_dir(value, "DATASET_DIR")
    metadata = path / "meta" / "info.json"
    if not metadata.is_file() or not (path / "data").is_dir():
        raise FileNotFoundError(f"Local LeRobot root must contain meta/info.json and data/: {path}")
    info = json.loads(metadata.read_text(encoding="utf-8"))
    if not info.get("total_frames", 0) or not info.get("features") or not info.get("fps", 0):
        raise ValueError(f"Incomplete LeRobot metadata: {metadata}")
    if not any((path / "data").rglob("*.parquet")):
        raise FileNotFoundError(f"No LeRobot parquet files under {path / 'data'}")
    if any(spec.get("dtype") == "video" for spec in info["features"].values()) and not (path / "videos").is_dir():
        raise FileNotFoundError(f"Dataset advertises video features but videos/ is missing: {path}")
    return path


def validate_train_config(config):
    counts = ("steps", "max_steps", "smoke_steps", "warmup_steps", "batch_size", "fsdp_devices",
              "gpus", "save_interval", "keep_period", "log_interval")
    if any(type(config.get(key)) is not int or config[key] <= 0 for key in counts):
        raise ValueError(f"Training counts must be positive integers: {', '.join(counts)}")
    if not 50 <= config["smoke_steps"] <= 100:
        raise ValueError("smoke_steps must be 50–100")
    if not config["warmup_steps"] < config["steps"] <= config["max_steps"] <= 10000:
        raise ValueError("Require warmup_steps < steps <= max_steps <= 10000")
    if config["batch_size"] % config["gpus"] or config["gpus"] % config["fsdp_devices"]:
        raise ValueError("Batch size must divide across GPUs, and FSDP must divide the GPU mesh")
    if config["keep_period"] % config["save_interval"]:
        raise ValueError("keep_period must be a multiple of save_interval")
    positive = ("peak_lr", "final_lr", "adam_epsilon", "gradient_clip")
    nonnegative = ("weight_decay", "min_free_gib")
    if any(not math.isfinite(config[key]) or config[key] <= 0 for key in positive):
        raise ValueError(f"Require positive finite values for {', '.join(positive)}")
    if any(not math.isfinite(config[key]) or config[key] < 0 for key in nonnegative):
        raise ValueError(f"Require nonnegative finite values for {', '.join(nonnegative)}")
    if config["final_lr"] > config["peak_lr"]:
        raise ValueError("final_lr must not exceed peak_lr")
    if len(config["adam_betas"]) != 2 or not all(0 <= beta < 1 for beta in config["adam_betas"]):
        raise ValueError("adam_betas must be two values in [0,1)")
    if type(config.get("seed")) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("seed must be a uint32 integer")
    return config


@dataclasses.dataclass(frozen=True)
class Settings:
    v2_config: str
    v2_checkpoint: Path
    dataset: Path
    assets: Path
    output: Path
    name: str
    env: dict


def v2_config_name(env):
    base = _required(env, "V2_CONFIG_NAME")
    if base == "pi05_v2_30k_mlr_vla":
        raise ValueError("V2_CONFIG_NAME must be the original V2 config")
    return base


def baseline_checkpoint(env):
    baseline = checkpoint_dir(_required(env, "V2_CHECKPOINT_DIR"))
    if baseline.name != "30000":
        raise ValueError("V2_CHECKPOINT_DIR must identify the V2 step directory named 30000")
    return baseline


def run_name(env):
    name = _required(env, "RUN_NAME")
    if not RUN_NAME.fullmatch(name) or name.endswith(".smoke"):
        raise ValueError("RUN_NAME must be a safe single directory name and cannot end in .smoke")
    return name


def run_output(env):
    return existing_dir(_required(env, "OUTPUT_DIR"), "OUTPUT_DIR") / "evaluation" / run_name(env)


def load_settings(env_path=None):
    env = read_env(env_path)
    base = v2_config_name(env)
    baseline = baseline_checkpoint(env)
    data = dataset_dir(_required(env, "DATASET_DIR"))
    assets = existing_dir(_required(env, "ASSETS_DIR"), "ASSETS_DIR")
    output = existing_dir(_required(env, "OUTPUT_DIR"), "OUTPUT_DIR")
    if not os.access(output, os.W_OK):
        raise PermissionError(f"OUTPUT_DIR is not writable: {output}")
    if any(output.is_relative_to(path) for path in (baseline, data, assets)):
        raise ValueError("OUTPUT_DIR must be outside the dataset, original checkpoint and original assets")
    return Settings(base, baseline, data, assets, output, run_name(env), env)


def check_space(output, min_free_gib):
    free = shutil.disk_usage(output).free / 2**30
    if free < min_free_gib:
        raise RuntimeError(f"Only {free:.1f} GiB free in {output}; need {min_free_gib} GiB")
    return free


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)
