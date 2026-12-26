"""LIBERO-Plus condition definitions and perturbation task resolver."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
PERTURBATION_DIMENSIONS = ("Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout")
ALL_CONDITIONS = ("Original",) + PERTURBATION_DIMENSIONS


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


def build_episode_specs(
    model_key: str,
    suites: Iterable[str],
    conditions: Iterable[str],
    tasks_per_suite: int = 10,
    trials_per_task: int = 50,
    base_seed: int = 7,
) -> list[EpisodeSpec]:
    specs: list[EpisodeSpec] = []
    for suite in suites:
        for condition in conditions:
            for task_idx in range(tasks_per_suite):
                for trial_idx in range(trials_per_task):
                    ep_id = f"{model_key}__{suite}__{condition}__t{task_idx:02d}_r{trial_idx:03d}"
                    seed = base_seed + task_idx * 1000 + trial_idx
                    specs.append(
                        EpisodeSpec(
                            episode_id=ep_id,
                            model_key=model_key,
                            suite=suite,
                            condition=condition,
                            task_index=task_idx,
                            trial_index=trial_idx,
                            seed=seed,
                            instruction=f"[{suite}/{condition}] task_{task_idx}",
                        )
                    )
    return specs
