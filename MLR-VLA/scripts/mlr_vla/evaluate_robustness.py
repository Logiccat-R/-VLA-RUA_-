"""Evaluate V2 and MLR-VLA on recorded V2 policy inputs and action targets."""

import argparse
import dataclasses
import gc
import json
from pathlib import Path
import time

import numpy as np

import settings

CONDITIONS = ("normal", "low", "high", "warm", "cold", "directional", "shadow", "highlight", "compound")


def perturb(image, condition, config):
    """Deterministic RGB transformations shared by validation and visualization."""
    from openpi.models import light_aug as light

    options = {
        "normal": lambda x: x,
        "low": lambda x: light.rgb_exposure(x, config["low_gain"]),
        "high": lambda x: light.rgb_exposure(x, config["high_gain"]),
        "warm": lambda x: light.apply_color_temperature(
            x, config["warm_kelvin"], config["reference_kelvin"], config["temperature_strength"],
        ),
        "cold": lambda x: light.apply_color_temperature(
            x, config["cold_kelvin"], config["reference_kelvin"], config["temperature_strength"],
        ),
        "directional": lambda x: light.apply_directional_lighting(
            x, config["direction_degrees"], config["direction_gain"],
        ),
        "shadow": lambda x: light.apply_shadow(
            x, config["shadow_center"], config["shadow_degrees"], config["shadow_opacity"], config["shadow_softness"],
        ),
        "highlight": lambda x: light.apply_highlight(
            x, config["highlight_center"], config["highlight_strength"], config["highlight_radius"],
        ),
        "compound": lambda x: light.apply_color_temperature(
            light.rgb_exposure(x, config["compound_gain"]), config["compound_kelvin"],
            config["reference_kelvin"], config["temperature_strength"],
        ),
    }
    return options[condition](image)


def parse_manifest(path, *, allow_training_overlap=False):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    split = manifest.get("split")
    if split not in ("held_out", "training_overlap"):
        raise ValueError("Manifest split must declare held_out or training_overlap")
    if split != "held_out" and not allow_training_overlap:
        raise ValueError("An overlapping split requires --allow-training-overlap and is reported as such")
    keys = manifest.get("camera_keys")
    if not isinstance(keys, list) or not keys or not all(isinstance(key, str) and key for key in keys):
        raise ValueError("camera_keys must list the original V2 policy image keys")
    if len(set(keys)) != len(keys) or manifest.get("ground_truth_units") != "v2_policy_output":
        raise ValueError("Camera keys must be unique and ground_truth_units must be v2_policy_output")
    trajectories = manifest.get("trajectories")
    if not isinstance(trajectories, list) or not trajectories or not all(isinstance(x, str) for x in trajectories):
        raise ValueError("Manifest must list recorded NPZ trajectories")
    paths = tuple((path.parent / name).resolve() for name in trajectories)
    if len(set(paths)) != len(paths) or not all(item.is_file() for item in paths):
        raise FileNotFoundError("Trajectory list contains duplicates or missing files")
    return split, keys, paths


def read_samples(trajectory, camera_keys):
    with np.load(trajectory, allow_pickle=False) as record:
        targets = record["gt_actions"]
        if targets.ndim != 3 or min(targets.shape) == 0 or not np.isfinite(targets).all():
            raise ValueError(f"gt_actions must be finite [T,horizon,action_dim]: {trajectory}")
        mask = record["action_valid"] if "action_valid" in record else np.ones(targets.shape[:2], dtype=bool)
        if mask.dtype != np.bool_ or mask.shape != targets.shape[:2] or not mask.any(axis=1).all():
            raise ValueError(f"action_valid must be [T,horizon] with at least one valid action per frame: {trajectory}")
        obs = {key: record[key] for key in record.files if key not in ("gt_actions", "action_valid")}
        for key, values in obs.items():
            if values.ndim == 0 or len(values) != len(targets):
                raise ValueError(f"Input {key} must have first dimension T: {trajectory}")
            if values.dtype.kind in "fc" and not np.isfinite(values).all():
                raise ValueError(f"Input {key} contains non-finite values: {trajectory}")
        for key in camera_keys:
            image = obs.get(key)
            if image is None or image.ndim != 4 or 3 not in (image.shape[1], image.shape[-1]) or image.dtype != np.uint8:
                raise ValueError(f"{key} must be [T,H,W,3] or [T,3,H,W] uint8 RGB: {trajectory}")
        for index, target in enumerate(targets):
            yield {key: values[index] for key, values in obs.items()}, target, mask[index]


def infer_checked(policy, obs, noise, target_shape):
    start = time.perf_counter()
    actions = np.asarray(policy.infer(obs, noise=noise)["actions"])
    elapsed = (time.perf_counter() - start) * 1000
    if actions.shape != target_shape or not np.isfinite(actions).all():
        raise ValueError(f"Invalid policy actions: shape {actions.shape}; expected finite {target_shape}")
    return actions, elapsed


def action_errors(prediction, target, normal_prediction, valid):
    error = np.asarray(prediction[valid], dtype=np.float64) - target[valid]
    deviation = np.asarray(prediction[valid], dtype=np.float64) - normal_prediction[valid]
    return np.array([np.abs(error).sum(), (error**2).sum(), np.abs(deviation).sum(), error.size])


def evaluate(policy, trajectories, camera_keys, config, noise_shape):
    import jax
    import jax.numpy as jnp

    totals = {name: np.zeros(4) for name in CONDITIONS}
    timings = {name: [] for name in CONDITIONS}
    rng = np.random.default_rng(config["seed"])
    transforms = {name: jax.jit(lambda x, condition=name: perturb(x, condition, config)) for name in CONDITIONS[1:]}
    for trajectory in trajectories:
        for obs, target, valid in read_samples(trajectory, camera_keys):
            noise = rng.standard_normal(noise_shape, dtype=np.float32)
            if not timings["normal"]:
                infer_checked(policy, obs, noise, target.shape)  # Exclude the first compilation from latency.
            normal, elapsed = infer_checked(policy, obs, noise, target.shape)
            totals["normal"] += action_errors(normal, target, normal, valid)
            timings["normal"].append(elapsed)
            for name, transform in transforms.items():
                altered = dict(obs)
                for key in camera_keys:
                    img = obs[key]
                    channel_first = img.shape[-1] != 3
                    hwc = np.moveaxis(img, 0, -1) if channel_first else img
                    output = transform(jnp.asarray(hwc, jnp.float32) / 255)
                    rgb = np.asarray(jnp.rint(255 * jnp.clip(output, 0, 1)), dtype=np.uint8)
                    altered[key] = np.moveaxis(rgb, -1, 0) if channel_first else rgb
                actions, elapsed = infer_checked(policy, altered, noise, target.shape)
                totals[name] += action_errors(actions, target, normal, valid)
                timings[name].append(elapsed)
    return {
        name: {"mae": float(a / n), "rmse": float(np.sqrt(s / n)), "consistency_mae": float(d / n),
               "frames": len(timings[name]), "latency_ms_mean": float(np.mean(timings[name])),
               "latency_ms_p95": float(np.percentile(timings[name], 95))}
        for name, (a, s, d, n) in totals.items()
    }


def select_candidate(baseline, candidates, relative_limit, absolute_slack):
    normal = baseline["normal"]["mae"]
    limit = normal + max(normal * relative_limit, absolute_slack)
    eligible = [path for path in candidates if candidates[path]["normal"]["mae"] <= limit]
    return min(eligible, key=lambda path: (
        np.mean([candidates[path][name]["mae"] for name in CONDITIONS[1:]]),
        candidates[path]["normal"]["mae"], path,
    ), default=None)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--env", type=Path)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--checkpoint", action="append", type=Path)
    cli.add_argument("--evaluation", type=Path, default=settings.CONFIG_DIR / "evaluation_config.yaml")
    cli.add_argument("--allow-training-overlap", action="store_true")
    cli.add_argument("--dry-run", action="store_true", help="One offline inference, with no robot connection")
    args = cli.parse_args(argv)
    try:
        env = settings.read_env(args.env)
        manifest = args.manifest or env.get("VALIDATION_MANIFEST")
        if not manifest:
            raise ValueError("Set VALIDATION_MANIFEST or pass --manifest")
        split, cameras, trajectories = parse_manifest(Path(manifest), allow_training_overlap=args.allow_training_overlap)
        for trajectory in trajectories:
            for _ in read_samples(trajectory, cameras):
                pass

        import jax
        from openpi.policies import policy_config
        from openpi.training import config
        from openpi.training.mlr_vla import CONFIG_NAME

        original = config.get_config(settings.v2_config_name(env))
        baseline_checkpoint = settings.baseline_checkpoint(env) if not args.dry_run or not args.checkpoint else None
        asset_root = settings.existing_dir(env["ASSETS_DIR"], "ASSETS_DIR")
        factory = dataclasses.replace(
            original.data, assets=dataclasses.replace(original.data.assets, assets_dir=str(asset_root)),
        )
        policy_spec = dataclasses.replace(original, model=dataclasses.replace(original.model, lighting_aug=None), data=factory)
        norm_stats = policy_spec.data.create(policy_spec.assets_dirs, policy_spec.model).norm_stats
        if not norm_stats or not {"state", "actions"} <= norm_stats.keys():
            raise ValueError("Missing V2 state/action normalization under ASSETS_DIR")
        noise_shape = (original.model.action_horizon, original.model.action_dim)
        if args.dry_run:
            files = args.checkpoint or [baseline_checkpoint]
            if len(files) != 1:
                raise ValueError("--dry-run accepts just one checkpoint")
            policy = policy_config.create_trained_policy(
                policy_spec, settings.checkpoint_dir(files[0]), norm_stats=norm_stats,
            )
            obs, target, _ = next(read_samples(trajectories[0], cameras))
            actions, elapsed = infer_checked(policy, obs, np.zeros(noise_shape, np.float32), target.shape)
            print(json.dumps({"shape": list(actions.shape), "min": float(actions.min()),
                              "max": float(actions.max()), "latency_ms": elapsed, "robot_commands": 0}))
            return
        output = settings.run_output(env)
        run_checkpoints = output.parent.parent / "checkpoints" / CONFIG_NAME / settings.run_name(env)
        candidates = args.checkpoint or sorted(
            (x for x in run_checkpoints.iterdir() if x.name.isdecimal() and (x / "params").is_dir()),
            key=lambda x: int(x.name),
        )
        if not candidates:
            raise ValueError("No MLR-VLA checkpoints found")
        candidates = [settings.checkpoint_dir(path) for path in candidates]
        if baseline_checkpoint in candidates or len(set(candidates)) != len(candidates):
            raise ValueError("Candidates must be unique and exclude the separately evaluated V2 baseline")
        experiment = settings.read_yaml(args.evaluation)
        results = {}
        for path in (baseline_checkpoint, *candidates):
            print(f"Evaluating {path}", flush=True)
            policy = policy_config.create_trained_policy(policy_spec, path, norm_stats=norm_stats)
            results[str(path)] = evaluate(policy, trajectories, cameras, experiment, noise_shape)
            del policy
            gc.collect()
            jax.clear_caches()
        baseline = results.pop(str(baseline_checkpoint))
        best = select_candidate(
            baseline, results, experiment["normal_mae_relative_limit"], experiment["normal_mae_absolute_slack"],
        )
        settings.write_json(output / "robustness.json", {
            "split": split, "manifest": str(manifest), "ground_truth_units": "v2_policy_output",
            "lighting": experiment, "baseline": baseline, "candidates": results,
        })
        settings.write_json(output / "best_checkpoint.json", {
            "checkpoint": best, "split": split, "deploy_command": "bash scripts/mlr_vla/serve.sh" if best else None,
        })
        print(f"Offline results: {output}")
    except (ValueError, OSError, KeyError, ImportError, RuntimeError, TypeError) as error:
        cli.exit(1, f"MLR-VLA evaluate: {error}\n")


if __name__ == "__main__":
    main()
