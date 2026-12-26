import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "mlr_vla"))
import evaluate_robustness as evaluate
import run
import settings


class WorkflowTests(unittest.TestCase):
    def test_yaml_and_path_failures(self):
        settings.validate_train_config(settings.read_yaml(settings.CONFIG_DIR / "train_config.yaml"))
        with TemporaryDirectory() as work:
            path = Path(work) / "server.env"
            with self.assertRaises(FileNotFoundError):
                settings.load_settings(path)
            path.write_text("V2_CONFIG_NAME=original_v2\nV2_CHECKPOINT_DIR=/not-existing\n", encoding="utf-8")
            with self.assertRaisesRegex(FileNotFoundError, "checkpoint"):
                settings.load_settings(path)
            path.write_text("V2_CONFIG_NAME=v2\nV2_CONFIG_NAME=v3\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "repeated"):
                settings.read_env(path)

    def test_all_cli_modes_parse_and_fail_closed(self):
        for mode in ("preflight", "smoke", "train", "resume", "serve"):
            with self.subTest(mode=mode):
                with TemporaryDirectory() as empty:
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "scripts" / "mlr_vla" / "run.py"),
                         "--env", str(Path(empty) / "absent.env"), mode],
                        capture_output=True, text=True, check=False,
                    )
                self.assertEqual(result.returncode, 1)
                self.assertIn("server.env.example", result.stderr)

    def test_action_metrics_selection_and_writable_json(self):
        value = evaluate.action_errors(
            np.array([[2, 4], [100, 100]]), np.array([[1, 2], [0, 0]]),
            np.array([[1, 5], [0, 0]]), np.array([True, False]),
        )
        np.testing.assert_array_equal(value, [3, 5, 2, 2])
        def scores(normal, perturbed):
            return {key: {"mae": normal if key == "normal" else perturbed} for key in evaluate.CONDITIONS}
        baseline = scores(1, 4)
        candidates = {"worse-normal": scores(1.2, 1), "best": scores(1, 2), "second": scores(0.99, 3)}
        self.assertEqual(evaluate.select_candidate(baseline, candidates, 0.05, 1e-6), "best")
        with TemporaryDirectory() as work:
            path = Path(work) / "result.json"
            settings.write_json(path, {"selected": "best"})
            self.assertEqual(json.loads(path.read_text()), {"selected": "best"})

    def test_resume_manifest_and_completed_checkpoint_guard(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            manifest = path / "run.json"
            ckpt = path / "checkpoints"
            settings.write_json(manifest, {"steps": 6000})
            ckpt.mkdir()
            with self.assertRaisesRegex(ValueError, "differ"):
                run.validate_resume(manifest, {"steps": 10000}, ckpt)
            with self.assertRaisesRegex(FileNotFoundError, "No completed"):
                run.validate_resume(manifest, {"steps": 6000}, ckpt)
            for item in ("params", "train_state"):
                subdir = ckpt / "1000" / item
                subdir.mkdir(parents=True)
                (subdir / "_METADATA").write_text("{}")
            run.validate_resume(manifest, {"steps": 6000}, ckpt)

    def test_validation_manifest_and_record_reader(self):
        with TemporaryDirectory() as work:
            path = Path(work)
            rgb = np.zeros((3, 8, 9, 3), dtype=np.uint8)
            np.savez(path / "example.npz", view=rgb, state=np.ones((3, 9)),
                     gt_actions=np.ones((3, 4, 2)), action_valid=np.ones((3, 4), dtype=bool))
            data = {"split": "held_out", "camera_keys": ["view"], "trajectories": ["example.npz"],
                    "ground_truth_units": "v2_policy_output"}
            settings.write_json(path / "manifest.json", data)
            split, cams, files = evaluate.parse_manifest(path / "manifest.json")
            self.assertEqual(split, "held_out")
            samples = list(evaluate.read_samples(files[0], cams))
            self.assertEqual(len(samples), 3)
            self.assertEqual(samples[0][1].shape, (4, 2))
            data["split"] = "training_overlap"
            settings.write_json(path / "manifest.json", data)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                evaluate.parse_manifest(path / "manifest.json")

    def test_offline_evaluation_loop_reuses_noise(self):
        class PolicyFixture:
            def __init__(self):
                self.noises = []
                self.image_shapes = []

            def infer(self, obs, *, noise):
                self.noises.append(noise.copy())
                self.image_shapes.append(obs["view"].shape)
                return {"actions": np.zeros((2, 1), dtype=np.float32)}

        with TemporaryDirectory() as work:
            trajectory = Path(work) / "one_frame.npz"
            np.savez(
                trajectory, view=np.full((1, 3, 8, 9), 112, dtype=np.uint8),
                gt_actions=np.ones((1, 2, 1), dtype=np.float32),
            )
            fixture = PolicyFixture()
            report = evaluate.evaluate(
                fixture, (trajectory,), ["view"],
                settings.read_yaml(settings.CONFIG_DIR / "evaluation_config.yaml"), (2, 1),
            )
        self.assertEqual(tuple(report), evaluate.CONDITIONS)
        self.assertEqual(len(fixture.noises), len(evaluate.CONDITIONS) + 1)
        for value in fixture.noises:
            np.testing.assert_array_equal(value, fixture.noises[0])
        self.assertTrue(all(shape == (3, 8, 9) for shape in fixture.image_shapes))
        self.assertTrue(all(item["mae"] == 1 and item["consistency_mae"] == 0 for item in report.values()))
