"""LIBERO-Plus condition definitions and perturbation variant resolver."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PERTURBATION_DIMENSIONS = ("Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout")
ALL_CONDITIONS = ("Original",) + PERTURBATION_DIMENSIONS

# Canonical mapping to LIBERO-Plus task_classification.json category labels
CONDITION_TO_CATEGORY: dict[str, str] = {
    "Camera": "Camera Viewpoints",
    "Robot": "Robot Initial States",
    "Language": "Language Instructions",
    "Light": "Light Conditions",
    "Background": "Background Textures",
    "Noise": "Sensor Noise",
    "Layout": "Objects Layout",
}

# Fallback filename/task-name tokens used in LIBERO-Plus BDDL variants
CONDITION_TOKENS: dict[str, tuple[str, ...]] = {
    "Camera": ("_view_", "camera", "cam_", "_hr", "_vr"),
    "Robot": ("_initstate", "robot_init", "qpos", "init_state"),
    "Language": ("_language", "_lang", "rewrite", "paraphrase"),
    "Light": ("_light", "diffuse", "specular", "shadow"),
    "Background": ("_table_", "_bg_", "background", "texture", "scene"),
    "Noise": ("_noise", "blur", "fog"),
    "Layout": ("_add", "_layout", "_move", "confound", "object_pose"),
}


@dataclass(frozen=True)
class EpisodeSpec:
    episode_id: str
    model_key: str
    suite: str
    condition: str
    task_index: int
    trial_index: int
    seed: int
    instruction: str
    resolved_task_index: int | None = None


def resolve_condition_task_indices(
    suite: str,
    condition: str,
    task_names: Sequence[str],
    classification_json: Path | None = None,
    allow_token_fallback: bool = False,
) -> list[int]:
    """Resolve task indices in a LIBERO/LIBERO-Plus suite matching a given condition."""
    if condition == "Original":
        return list(range(min(10, len(task_names))))

    if condition not in CONDITION_TO_CATEGORY:
        raise ValueError(f"Unsupported condition: {condition}")

    target_cat = CONDITION_TO_CATEGORY[condition].lower()
    matched: list[int] = []

    if classification_json is not None and classification_json.exists():
        raw = json.loads(classification_json.read_text(encoding="utf-8"))
        suite_entries = raw.get(suite, raw) if isinstance(raw, dict) else []
        if isinstance(suite_entries, list):
            allowed_names = {
                str(item.get("name", "")).removesuffix(".bddl")
                for item in suite_entries
                if isinstance(item, dict)
                and target_cat in str(item.get("category", "")).lower()
            }
            for idx, name in enumerate(task_names):
                stem = Path(name).stem
                if name in allowed_names or stem in allowed_names:
                    matched.append(idx)
        elif isinstance(suite_entries, dict):
            for idx, name in enumerate(task_names):
                stem = Path(name).stem
                cat_val = suite_entries.get(name) or suite_entries.get(stem) or ""
                if target_cat in str(cat_val).lower():
                    matched.append(idx)

    if not matched and allow_token_fallback:
        tokens = CONDITION_TOKENS[condition]
        for idx, name in enumerate(task_names):
            low = name.lower()
            if any(tok in low for tok in tokens):
                matched.append(idx)

    if not matched:
        raise RuntimeError(
            f"Unable to resolve exact LIBERO-Plus variants for suite={suite!r}, condition={condition!r} "
            f"(total tasks in suite={len(task_names)}). Upstream LIBERO-Plus requires "
            f"libero/libero/benchmark/task_classification.json (or explicit --classification-json) "
            f"to avoid substring collisions such as shared _view_/_initstate suffixes."
        )
    return matched


def build_episode_specs(
    model_key: str,
    suites: Iterable[str],
    conditions: Iterable[str],
    tasks_per_suite: int = 10,
    trials_per_task: int = 50,
    base_seed: int = 7,
    perturbation_trials: int = 1,
    variant_indices_by_suite_condition: Mapping[tuple[str, str], Sequence[int]] | None = None,
    max_variants_per_suite: int | None = None,
) -> list[EpisodeSpec]:
    """Build episode schedule.

    - Original: tasks_per_suite (default 10) x trials_per_task (default 50).
    - Perturbation conditions: all matched LIBERO-Plus variants (when resolved) x perturbation_trials (default 1).
    """
    specs: list[EpisodeSpec] = []
    for suite in suites:
        for condition in conditions:
            if condition == "Original":
                task_pairs = [(i, i) for i in range(tasks_per_suite)]
                n_trials = trials_per_task
            else:
                n_trials = perturbation_trials
                if variant_indices_by_suite_condition and (suite, condition) in variant_indices_by_suite_condition:
                    resolved = list(variant_indices_by_suite_condition[(suite, condition)])
                    if max_variants_per_suite is not None:
                        resolved = resolved[:max_variants_per_suite]
                    task_pairs = [(pos, r_idx) for pos, r_idx in enumerate(resolved)]
                else:
                    n_tasks = max_variants_per_suite if max_variants_per_suite is not None else tasks_per_suite
                    task_pairs = [(i, None) for i in range(n_tasks)]

            for pos_idx, resolved_idx in task_pairs:
                for trial_idx in range(n_trials):
                    ep_id = f"{model_key}__{suite}__{condition}__t{pos_idx:04d}_r{trial_idx:03d}"
                    seed = base_seed + pos_idx * 1000 + trial_idx
                    specs.append(
                        EpisodeSpec(
                            episode_id=ep_id,
                            model_key=model_key,
                            suite=suite,
                            condition=condition,
                            task_index=pos_idx,
                            trial_index=trial_idx,
                            seed=seed,
                            instruction=f"[{suite}/{condition}] task_{pos_idx}",
                            resolved_task_index=resolved_idx,
                        )
                    )
    return specs
