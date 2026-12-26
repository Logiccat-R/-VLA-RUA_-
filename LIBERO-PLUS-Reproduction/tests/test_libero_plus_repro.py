import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from libero_plus_repro.config import load_models_config, load_perturbations_config, load_suites_config
from libero_plus_repro.evaluator import run_evaluation
from libero_plus_repro.metrics import compute_relative_error_report
from libero_plus_repro.perturbations import ALL_CONDITIONS, SUITES
from libero_plus_repro.registry import create_adapter, list_registered_models


class TestLiberoPlusRepro(unittest.TestCase):
    def test_all_11_models_registered(self):
        models = list_registered_models()
        expected = {
            "openvla", "openvla_oft", "openvla_oft_w", "openvla_oft_m",
            "pi0", "pi0_fast", "nora", "worldvla", "univla", "ript_vla", "pi05",
        }
        self.assertEqual(set(models), expected)

    def test_suites_and_perturbations_complete(self):
        suites = load_suites_config()
        perts = load_perturbations_config()
        self.assertEqual(set(suites.keys()), set(SUITES))
        self.assertEqual(set(perts.keys()), set(ALL_CONDITIONS))
        total_variants = sum(s["public_variants"]["Total"] for s in suites.values())
        self.assertEqual(total_variants, 10030)

    def test_all_adapters_instantiate_and_resolve_checkpoints(self):
        for model_key in list_registered_models():
            adapter = create_adapter(model_key, dry_run=True)
            for suite in SUITES:
                ckpt = adapter.resolve_checkpoint(suite)
                self.assertTrue(len(ckpt) > 0, f"Missing checkpoint for {model_key}/{suite}")

    def test_evaluation_logging_and_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "eval.jsonl"
            res1 = run_evaluation(
                model_keys=["openvla", "openvla_oft_m", "pi05"],
                suites=["libero_spatial", "libero_10"],
                conditions=["Original", "Light"],
                output_log=log_file,
                tasks_per_suite=1,
                trials_per_task=1,
                seed=7,
                resume=True,
                dry_run=True,
            )
            self.assertEqual(res1["executed"], 12)
            self.assertEqual(res1["skipped_resumed"], 0)

            res2 = run_evaluation(
                model_keys=["openvla", "openvla_oft_m", "pi05"],
                suites=["libero_spatial", "libero_10"],
                conditions=["Original", "Light"],
                output_log=log_file,
                tasks_per_suite=1,
                trials_per_task=1,
                seed=7,
                resume=True,
                dry_run=True,
            )
            self.assertEqual(res2["executed"], 0)
            self.assertEqual(res2["skipped_resumed"], 12)
            lines = [json.loads(x) for x in log_file.read_text(encoding="utf-8").splitlines() if x.strip()]
            self.assertEqual(len(lines), 12)

    def test_relative_error_statistics(self):
        report = compute_relative_error_report(
            measured_path=ROOT / "data" / "group_reproduction_results.csv",
            paper_original_path=ROOT / "data" / "paper_table1_original.csv",
            paper_public_path=ROOT / "data" / "paper_table2_public.csv",
            threshold_pct=5.0,
        )
        self.assertEqual(report["original_total"], 10)
        self.assertEqual(report["original_within_threshold"], 10)
        self.assertEqual(report["perturbations_total"], 70)
        self.assertAlmostEqual(report["average_drop_pp_by_perturbation"]["Camera"], 62.11, places=1)
        self.assertAlmostEqual(report["average_drop_pp_by_perturbation"]["Robot"], 60.05, places=1)




    def test_resolve_condition_task_indices_classification_and_fallback(self):
        from libero_plus_repro.perturbations import resolve_condition_task_indices
        task_names = [
            "pick_up_bowl_0.bddl",
            "pick_up_bowl_light_diffuse_1.bddl",
            "pick_up_bowl_view_cam_2.bddl",
            "pick_up_bowl_initstate_3.bddl",
        ]
        # Fallback token matching
        # Without classification_json, default strict mode must refuse substring guessing
        with self.assertRaises(RuntimeError):
            resolve_condition_task_indices("libero_spatial", "Camera", task_names)
        # Explicit token fallback still works when opted in
        self.assertEqual(resolve_condition_task_indices("libero_spatial", "Light", task_names, allow_token_fallback=True), [1])
        self.assertEqual(resolve_condition_task_indices("libero_spatial", "Camera", task_names, allow_token_fallback=True), [2])
        self.assertEqual(resolve_condition_task_indices("libero_spatial", "Robot", task_names, allow_token_fallback=True), [3])

        # Classification JSON matching
        with tempfile.TemporaryDirectory() as td:
            cls_path = Path(td) / "task_classification.json"
            cls_path.write_text(json.dumps({
                "libero_spatial": [
                    {"name": "pick_up_bowl_light_diffuse_1.bddl", "category": "Light Conditions"},
                    {"name": "pick_up_bowl_view_cam_2.bddl", "category": "Camera Viewpoints"},
                ]
            }), encoding="utf-8")
            self.assertEqual(
                resolve_condition_task_indices("libero_spatial", "Light", task_names, cls_path),
                [1],
            )

        # Must raise rather than silently falling back to Original when variants are absent
        with self.assertRaises(RuntimeError):
            resolve_condition_task_indices("libero_spatial", "Noise", ["plain_task_0.bddl", "plain_task_1.bddl"])



    def test_upstream_bddl_path_helper_and_full_variant_schedule(self):
        from libero_plus_repro.evaluator import _get_task_bddl_file_path
        from libero_plus_repro.perturbations import build_episode_specs

        class UpstreamSuite:
            def get_task_bddl_file_path(self, idx: int) -> str:
                return f"/assets/task_{idx}_light.bddl"

        class LegacySuite:
            def get_task_bddl_file(self, idx: int) -> str:
                return f"/assets/legacy_{idx}.bddl"

        self.assertEqual(_get_task_bddl_file_path(UpstreamSuite(), 3), "/assets/task_3_light.bddl")
        self.assertEqual(_get_task_bddl_file_path(LegacySuite(), 2), "/assets/legacy_2.bddl")

        # Verify Light schedules all 1,142 matched variants x 1 trial each (286+286+285+285 = 1142)
        variant_map = {
            ("libero_spatial", "Light"): list(range(286)),
            ("libero_object", "Light"): list(range(286)),
            ("libero_goal", "Light"): list(range(285)),
            ("libero_10", "Light"): list(range(285)),
        }
        light_specs = build_episode_specs(
            model_key="openvla_oft",
            suites=SUITES,
            conditions=["Light"],
            variant_indices_by_suite_condition=variant_map,
        )
        self.assertEqual(len(light_specs), 1142)
        self.assertTrue(all(s.trial_index == 0 for s in light_specs))
        self.assertEqual(light_specs[0].resolved_task_index, 0)
        self.assertEqual(light_specs[-1].resolved_task_index, 284)

        # Verify Original keeps 10 tasks x 50 trials = 2,000 episodes across 4 suites
        orig_specs = build_episode_specs(
            model_key="openvla_oft",
            suites=SUITES,
            conditions=["Original"],
        )
        self.assertEqual(len(orig_specs), 2000)


if __name__ == "__main__":
    unittest.main()
