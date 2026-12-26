"""Validate V2 assets and dispatch the existing OpenPI trainer or policy server."""

import argparse
import contextlib
import dataclasses
import hashlib
import json
import logging
import os
from pathlib import Path
import subprocess
import sys

import settings


def configs(paths, training, light, *, mode):
    from openpi.models.light_aug import LightingAugConfig
    from openpi.training import config
    from openpi.training.mlr_vla import build_mlr_vla_config

    original = config.get_config(paths.v2_config)
    experiment = paths.name + ".smoke" if mode == "smoke" else paths.name
    derived = build_mlr_vla_config(
        original, paths.v2_checkpoint, paths.dataset, paths.assets,
        output_dir=paths.output, exp_name=experiment, training=training,
        lighting=LightingAugConfig(**light), resume=mode == "resume",
        smoke_steps=training["smoke_steps"] if mode == "smoke" else None,
    )
    return original, derived


def check_devices(config):
    import jax

    try:
        devices = jax.local_devices(backend="gpu")
    except RuntimeError as error:
        raise RuntimeError("CUDA JAX GPU backend unavailable; use the existing server environment") from error
    if jax.process_count() != 1 or len(devices) != config["gpus"]:
        raise RuntimeError(f"Expected one process with {config['gpus']} GPUs, got {devices}")
    if not all("H100" in device.device_kind for device in devices):
        raise RuntimeError(f"Expected H100 GPUs, got {devices}")
    return [device.device_kind for device in devices]


def validate_resume(meta_path, manifest, checkpoint_dir):
    if not meta_path.is_file():
        raise FileNotFoundError(f"Run manifest needed for resume: {meta_path}")
    if json.loads(meta_path.read_text(encoding="utf-8")) != json.loads(json.dumps(manifest)):
        raise ValueError("Resume inputs or hyperparameters differ from the saved run manifest")
    if not checkpoint_dir.is_dir():
        raise FileNotFoundError(f"No checkpoint run directory to resume: {checkpoint_dir}")
    if not any(
        item.name.isdecimal() and (item / "train_state").is_dir() and (item / "params").is_dir()
        and any((item / "train_state").iterdir()) and any((item / "params").iterdir())
        for item in checkpoint_dir.iterdir()
    ):
        raise FileNotFoundError(f"No completed checkpoint with params and optimizer state: {checkpoint_dir}")


class LogTee:
    def __init__(self, stream, log):
        self.stream = stream
        self.log = log

    def write(self, content):
        self.log.write(content)
        return self.stream.write(content)

    def flush(self):
        self.log.flush()
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def describe(paths, train, light, original, derived):
    asset_id = derived.data.assets.asset_id
    return {
        "original_v2_config": original.name,
        "baseline_checkpoint": str(paths.v2_checkpoint),
        "dataset": str(paths.dataset),
        "dataset_info_sha256": _sha256(paths.dataset / "meta" / "info.json"),
        "assets": str(paths.assets),
        "norm_stats_sha256": _sha256(paths.assets / asset_id / "norm_stats.json"),
        "asset_id": asset_id,
        "model": dataclasses.asdict(original.model),
        "ema_decay": original.ema_decay,
        "run": derived.exp_name,
        "training": train,
        "lighting": light,
    }


def training_preflight(paths, train, derived, *, data_probe):
    free = settings.check_space(paths.output, train["min_free_gib"])
    devices = check_devices(train)
    note = f"preflight: {devices}, {free:.1f} GiB free, global batch {derived.batch_size}"
    try:
        mount = subprocess.check_output(
            ["findmnt", "-n", "-T", str(paths.output), "-o", "TARGET,SOURCE,FSTYPE"], text=True,
        ).strip()
        note += f", output filesystem: {mount}"
    except (OSError, subprocess.CalledProcessError):
        pass
    print(note, flush=True)
    if data_probe:
        import numpy as np

        from openpi.training import data_loader

        one = dataclasses.replace(derived, batch_size=1, num_workers=0)
        observations, actions = next(iter(data_loader.create_data_loader(one, num_batches=1, framework="pytorch")))
        if not np.isfinite(np.asarray(actions)).all() or not np.isfinite(np.asarray(observations.state)).all():
            raise ValueError("First real data batch contains non-finite actions or state")
        if not all(np.isfinite(np.asarray(image)).all() for image in observations.images.values()):
            raise ValueError("First real data batch contains non-finite camera pixels")
        print(f"V2 sample: cameras={list(observations.images)}, state={observations.state.shape}, "
              f"actions={actions.shape}", flush=True)
        if actions.shape[1:] != (derived.model.action_horizon, derived.model.action_dim):
            raise ValueError("Real dataset transforms did not produce the inherited action specification")


def run_training(paths, mode, train, light, original, derived):
    training_preflight(paths, train, derived, data_probe=mode == "preflight")
    manifest = describe(paths, train, light, original, derived)
    if mode == "preflight":
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    import fcntl

    logs = paths.output / "logs"
    logs.mkdir(exist_ok=True)
    with (logs / f"{derived.exp_name}.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another trainer owns run {derived.exp_name}") from error
        with (logs / f"{derived.exp_name}.log").open("a", encoding="utf-8", buffering=1) as log:
            stdout, stderr = LogTee(sys.stdout, log), LogTee(sys.stderr, log)
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                # Leave tqdm progress in the terminal and keep the same output in the persistent log.
                logging.basicConfig(stream=stderr, level=logging.INFO, force=True)
                try:
                    launch_trainer(paths, mode, derived, manifest)
                except Exception:
                    logging.exception("Training stage %s failed", mode)
                    raise


def launch_trainer(paths, mode, derived, manifest):
    from openpi.training.mlr_vla import CONFIG_NAME

    if derived.checkpoint_dir != paths.output / "checkpoints" / CONFIG_NAME / derived.exp_name:
        raise RuntimeError("Unexpected checkpoint output path")
    meta_path = paths.output / "logs" / f"{derived.exp_name}.run.json"
    if mode == "resume":
        validate_resume(meta_path, manifest, derived.checkpoint_dir)
    else:
        if meta_path.exists() or derived.checkpoint_dir.exists():
            raise FileExistsError("Run already exists. Use resume.sh or change RUN_NAME.")
        settings.write_json(meta_path, manifest)

    sys.path.insert(0, str(settings.ROOT / "scripts"))
    import train as official_train

    official_train.main(derived)
    final = derived.checkpoint_dir / str(derived.num_train_steps)
    settings.checkpoint_dir(final)
    norm = final / "assets" / derived.data.assets.asset_id / "norm_stats.json"
    if not norm.is_file() or not (final / "train_state").is_dir():
        raise RuntimeError(f"Final checkpoint is missing training state or its V2 normalization assets: {final}")
    print(f"Verified checkpoint structure: {final}", flush=True)


def serve(env, args):
    from openpi.policies import policy_config
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from openpi.training import config

    selected = args.checkpoint or env.get("POLICY_CHECKPOINT_DIR")
    if not selected:
        selection = settings.run_output(env) / "best_checkpoint.json"
        if not selection.is_file():
            raise ValueError("Set POLICY_CHECKPOINT_DIR or run offline checkpoint evaluation")
        selected = json.loads(selection.read_text(encoding="utf-8")).get("checkpoint")
    if not selected:
        raise ValueError("No candidate met the offline selection criteria")
    checkpoint = settings.checkpoint_dir(selected)
    base = config.get_config(settings.v2_config_name(env))
    clean_model = dataclasses.replace(base.model, lighting_aug=None)
    data = dataclasses.replace(
        base.data, assets=dataclasses.replace(base.data.assets, assets_dir=str(checkpoint / "assets")),
    )
    policy = policy_config.create_trained_policy(dataclasses.replace(base, model=clean_model, data=data), checkpoint)
    host = env.get("POLICY_HOST", "127.0.0.1")
    port = int(env.get("POLICY_PORT", "8000"))
    server = WebsocketPolicyServer(policy=policy, host=host, port=port, metadata=policy.metadata)
    logging.info("WebSocket policy listening on %s:%d (no robot client started)", host, port)
    server.serve_forever()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--env", type=Path, help="Path to server.env")
    cli.add_argument("--training", type=Path, default=settings.CONFIG_DIR / "train_config.yaml")
    cli.add_argument("--lighting", type=Path, default=settings.CONFIG_DIR / "lighting_config.yaml")
    cli.add_argument("--checkpoint", type=Path, help="Explicit serve checkpoint")
    commands = cli.add_subparsers(dest="mode", required=True)
    for mode in ("preflight", "smoke", "train", "resume"):
        commands.add_parser(mode)
    commands.add_parser("serve")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    try:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        if args.mode == "serve":
            serve(settings.read_env(args.env), args)
            return
        paths = settings.load_settings(args.env)
        train = settings.validate_train_config(settings.read_yaml(args.training))
        light = settings.read_yaml(args.lighting)
        original, derived = configs(paths, train, light, mode=args.mode)
        run_training(paths, args.mode, train, light, original, derived)
    except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError) as error:
        cli.exit(1, f"MLR-VLA {args.mode}: {error}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
