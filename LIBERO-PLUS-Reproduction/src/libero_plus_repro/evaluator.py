"""Unified evaluation runner with seed control, checkpoint resume, and JSONL episode logging."""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
from typing import Any
import numpy as np

from .adapters import ObservationPacket
from .config import load_models_config, load_suites_config
from .metrics import aggregate_episode_jsonl
from .perturbations import (
    ALL_CONDITIONS,
    CONDITION_TO_CATEGORY,
    SUITES,
    EpisodeSpec,
    build_episode_specs,
    resolve_condition_task_indices,
)
from .registry import create_adapter


def load_completed_episode_ids(log_path: Path) -> set[str]:
    done: set[str] = set()
    if not log_path.exists():
        return done
    with log_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                if "episode_id" in rec:
                    done.add(rec["episode_id"])
            except json.JSONDecodeError:
                continue
    return done


def _discover_default_classification_json() -> Path | None:
    """Locate LIBERO-Plus task_classification.json if installed in the environment."""
    try:
        import libero
        root = Path(libero.__file__).resolve().parent
        for cand in (
            root / "libero" / "benchmark" / "task_classification.json",
            root / "benchmark" / "task_classification.json",
            root.parent / "libero" / "libero" / "benchmark" / "task_classification.json",
            root / "libero" / "assets" / "task_classification.json",
            root.parent / "libero" / "libero" / "assets" / "task_classification.json",
            root.parent / "task_classification.json",
        ):
            if cand.exists():
                return cand
    except Exception:
        pass
    return None


def _get_task_bddl_file_path(task_suite: Any, task_id: int) -> str:
    """Compatible wrapper for upstream LIBERO/LIBERO-Plus task BDDL path lookup."""
    if hasattr(task_suite, "get_task_bddl_file_path"):
        return str(task_suite.get_task_bddl_file_path(task_id))
    if hasattr(task_suite, "get_task_bddl_file"):
        return str(task_suite.get_task_bddl_file(task_id))
    raise AttributeError(
        "LIBERO task_suite provides neither get_task_bddl_file_path nor get_task_bddl_file"
    )


def _resolve_suite_variant_indices(
    suites: list[str],
    conditions: list[str],
    classification_json: Path | None = None,
) -> dict[tuple[str, str], list[int]]:
    """Resolve all LIBERO-Plus task indices per (suite, condition) from installed benchmark."""
    from libero.libero import benchmark

    bench_dict = benchmark.get_benchmark_dict()
    cls_path = classification_json or _discover_default_classification_json()
    resolved_map: dict[tuple[str, str], list[int]] = {}
    for suite in suites:
        task_suite = bench_dict[suite]()
        n_tasks = task_suite.get_num_tasks()
        task_names = [_get_task_bddl_file_path(task_suite, i) for i in range(n_tasks)]
        for condition in conditions:
            if condition == "Original":
                continue
            resolved_map[(suite, condition)] = resolve_condition_task_indices(
                suite=suite,
                condition=condition,
                task_names=task_names,
                classification_json=cls_path,
            )
    return resolved_map


def _run_libero_episode(
    adapter: Any,
    spec: EpisodeSpec,
    max_steps: int,
    classification_json: Path | None = None,
) -> dict[str, Any]:
    """Execute one episode against LIBERO-Plus MuJoCo simulator using condition-matched variants."""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv

    bench_dict = benchmark.get_benchmark_dict()
    task_suite = bench_dict[spec.suite]()

    if spec.resolved_task_index is not None:
        resolved_task_idx = spec.resolved_task_index
    else:
        n_tasks = task_suite.get_num_tasks()
        task_names = [_get_task_bddl_file_path(task_suite, i) for i in range(n_tasks)]
        cls_path = classification_json or _discover_default_classification_json()
        matched_indices = resolve_condition_task_indices(
            suite=spec.suite,
            condition=spec.condition,
            task_names=task_names,
            classification_json=cls_path,
        )
        resolved_task_idx = matched_indices[spec.task_index % len(matched_indices)]

    task = task_suite.get_task(resolved_task_idx)
    bddl_file = _get_task_bddl_file_path(task_suite, resolved_task_idx)

    env = OffScreenRenderEnv(
        bddl_file_name=bddl_file,
        camera_heights=256,
        camera_widths=256,
    )
    env.seed(spec.seed)
    obs_raw = env.reset()
    init_states = task_suite.get_task_init_states(resolved_task_idx)
    if len(init_states) > 0:
        obs_raw = env.set_init_state(init_states[spec.trial_index % len(init_states)])

    adapter.reset()
    t0 = time.perf_counter()
    success = False
    step = 0
    while step < max_steps:
        obs_pkt = ObservationPacket(
            agentview_rgb=obs_raw["agentview_image"][::-1, ::-1],
            wrist_rgb=obs_raw.get("robot0_eye_in_hand_image", None),
            proprio=obs_raw.get("robot0_eef_pos", None),
            instruction=task.language,
            suite=spec.suite,
            condition=spec.condition,
        )
        chunk = adapter.predict(obs_pkt)
        for act in chunk.actions:
            obs_raw, _, done, _ = env.step(act.tolist())
            step += 1
            if done:
                success = True
                break
            if step >= max_steps:
                break
        if success:
            break
    elapsed = round(time.perf_counter() - t0, 3)
    env.close()
    return {
        "episode_id": spec.episode_id,
        "model": spec.model_key,
        "suite": spec.suite,
        "condition": spec.condition,
        "libero_plus_category": CONDITION_TO_CATEGORY.get(spec.condition, "Original"),
        "task_index": spec.task_index,
        "resolved_task_index": resolved_task_idx,
        "bddl_file": Path(bddl_file).name,
        "trial_index": spec.trial_index,
        "seed": spec.seed,
        "steps": step,
        "success": success,
        "elapsed_sec": elapsed,
        "mode": "sim",
    }


def _run_dry_episode(adapter: Any, spec: EpisodeSpec) -> dict[str, Any]:
    """Deterministic pipeline validation episode without requiring GPU or MuJoCo display."""
    rng = np.random.default_rng(spec.seed)
    adapter.reset()
    obs = ObservationPacket(
        agentview_rgb=np.zeros((224, 224, 3), dtype=np.uint8),
        wrist_rgb=np.zeros((224, 224, 3), dtype=np.uint8) if adapter.use_wrist_camera else None,
        proprio=np.zeros((8,), dtype=np.float32) if adapter.use_proprio else None,
        instruction=spec.instruction,
        suite=spec.suite,
        condition=spec.condition,
    )
    chunk = adapter.predict(obs, rng=rng)
    assert chunk.actions.ndim == 2 and chunk.actions.shape[1] == 7
    return {
        "episode_id": spec.episode_id,
        "model": spec.model_key,
        "suite": spec.suite,
        "condition": spec.condition,
        "libero_plus_category": CONDITION_TO_CATEGORY.get(spec.condition, "Original"),
        "task_index": spec.task_index,
        "trial_index": spec.trial_index,
        "seed": spec.seed,
        "action_chunk_shape": list(chunk.actions.shape),
        "checkpoint": adapter.resolve_checkpoint(spec.suite),
        "success": True,
        "mode": "pipeline_validation",
    }


def run_evaluation(
    model_keys: list[str],
    suites: list[str],
    conditions: list[str],
    output_log: Path,
    tasks_per_suite: int = 10,
    trials_per_task: int = 50,
    perturbation_trials: int = 1,
    max_variants_per_suite: int | None = None,
    seed: int = 7,
    device: str = "cuda",
    resume: bool = True,
    dry_run: bool = False,
    classification_json: Path | None = None,
) -> dict[str, Any]:
    suites_cfg = load_suites_config()
    output_log.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_episode_ids(output_log) if resume else set()
    executed = 0
    skipped = 0

    variant_map: dict[tuple[str, str], list[int]] | None = None
    if not dry_run and any(c != "Original" for c in conditions):
        variant_map = _resolve_suite_variant_indices(
            suites=suites,
            conditions=conditions,
            classification_json=classification_json,
        )

    with output_log.open("a" if resume else "w", encoding="utf-8") as fh:
        for model_key in model_keys:
            adapter = create_adapter(model_key, device=device, dry_run=dry_run)
            specs = build_episode_specs(
                model_key=model_key,
                suites=suites,
                conditions=conditions,
                tasks_per_suite=tasks_per_suite,
                trials_per_task=trials_per_task,
                base_seed=seed,
                perturbation_trials=perturbation_trials,
                variant_indices_by_suite_condition=variant_map,
                max_variants_per_suite=max_variants_per_suite,
            )
            loaded_suite = None
            for spec in specs:
                if spec.episode_id in completed:
                    skipped += 1
                    continue
                if loaded_suite != spec.suite:
                    adapter.load(spec.suite)
                    loaded_suite = spec.suite
                max_steps = int(suites_cfg.get(spec.suite, {}).get("max_steps", 300))
                rec = (
                    _run_dry_episode(adapter, spec)
                    if dry_run
                    else _run_libero_episode(adapter, spec, max_steps, classification_json=classification_json)
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                completed.add(spec.episode_id)
                executed += 1

    return {
        "output_log": str(output_log),
        "executed": executed,
        "skipped_resumed": skipped,
        "summary": aggregate_episode_jsonl(output_log),
    }


def build_parser() -> argparse.ArgumentParser:
    all_models = list(load_models_config().keys())
    parser = argparse.ArgumentParser(description="LIBERO-Plus 10-model + pi0.5 evaluation entrypoint")
    parser.add_argument("--models", nargs="+", default=["openvla_oft_m"], choices=all_models + ["all"])
    parser.add_argument("--suites", nargs="+", default=list(SUITES), choices=list(SUITES) + ["all"])
    parser.add_argument("--conditions", nargs="+", default=["Original", "Light"], choices=list(ALL_CONDITIONS) + ["all"])
    parser.add_argument("--tasks-per-suite", type=int, default=10, help="Tasks per suite for Original condition (default: 10)")
    parser.add_argument("--trials-per-task", type=int, default=50, help="Trials per task for Original condition (default: 50)")
    parser.add_argument("--perturbation-trials", type=int, default=1, help="Trials per perturbation variant (default: 1, matching LIBERO-Plus)")
    parser.add_argument("--max-variants-per-suite", type=int, default=None, help="Optional cap on perturbation variants per suite (default: all matched variants)")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--classification-json", type=Path, default=None, help="Path to LIBERO-Plus task_classification.json")
    parser.add_argument("--output-log", type=Path, default=Path("logs/episodes.jsonl"))
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run adapter & logging pipeline validation without GPU")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    models = list(load_models_config().keys()) if "all" in args.models else args.models
    suites = list(SUITES) if "all" in args.suites else args.suites
    conditions = list(ALL_CONDITIONS) if "all" in args.conditions else args.conditions
    result = run_evaluation(
        model_keys=models,
        suites=suites,
        conditions=conditions,
        output_log=args.output_log,
        tasks_per_suite=args.tasks_per_suite,
        trials_per_task=args.trials_per_task,
        perturbation_trials=args.perturbation_trials,
        max_variants_per_suite=args.max_variants_per_suite,
        seed=args.seed,
        device=args.device,
        resume=not args.no_resume,
        dry_run=args.dry_run,
        classification_json=args.classification_json,
    )
    print(json.dumps({k: v for k, v in result.items() if k != "summary"}, ensure_ascii=False, indent=2))
    print(f"Aggregated groups: {len(result['summary'])}")


if __name__ == "__main__":
    main()
