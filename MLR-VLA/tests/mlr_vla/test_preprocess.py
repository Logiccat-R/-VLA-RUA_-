"""Exercise the real preprocessing function without the heavyweight model imports."""

import ast
from collections.abc import Sequence
import dataclasses
import logging
from pathlib import Path
from types import SimpleNamespace
import unittest

import augmax
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import light_aug


@dataclasses.dataclass
class Observation:
    images: dict
    image_masks: dict
    state: jax.Array
    tokenized_prompt: jax.Array
    tokenized_prompt_mask: jax.Array
    token_ar_mask: jax.Array | None = None
    token_loss_mask: jax.Array | None = None


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "src" / "openpi" / "models" / "model.py"
KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")


def isolated_preprocessor():
    source = ast.parse(MODEL_PATH.read_text(encoding="utf-8"))
    preprocess = next(node for node in source.body if isinstance(node, ast.FunctionDef)
                      and node.name == "preprocess_observation")
    scope = {
        "jax": jax, "jnp": jnp, "augmax": augmax, "light_aug": light_aug, "Observation": Observation,
        "IMAGE_KEYS": KEYS, "IMAGE_RESOLUTION": (24, 24), "Sequence": Sequence,
        "at": SimpleNamespace(KeyArrayLike=jax.Array), "logger": logging.getLogger("integration"),
    }
    exec(compile(ast.Module(body=[preprocess], type_ignores=[]), str(MODEL_PATH), "exec"), scope)
    return scope["preprocess_observation"]


class PreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = jax.random.key(13)
        rgb = jax.random.uniform(cls.key, (2, 24, 24, 3), minval=-0.6, maxval=0.8)
        cls.obs = Observation(
            dict.fromkeys(KEYS, rgb), {"right_wrist_0_rgb": jnp.array([False, True])},
            jnp.ones((2, 7)), jnp.arange(12).reshape((2, 6)), jnp.ones((2, 6), bool),
        )
        cls.preprocess = staticmethod(isolated_preprocessor())

    def test_training_baseline_preserves_upstream_wrist_jitter(self):
        rgb = self.obs.images["left_wrist_0_rgb"] / 2.0 + 0.5
        jitter = augmax.Chain(augmax.ColorJitter(brightness=0.3, contrast=0.4, saturation=0.5))
        reference = jax.vmap(jitter)(jax.random.split(self.key, 2), rgb) * 2 - 1
        np.testing.assert_array_equal(
            self.preprocess(self.key, self.obs, train=True).images["left_wrist_0_rgb"], reference,
        )

    def test_normal_branch_and_inference_disable_colorjitter(self):
        normal = light_aug.LightingAugConfig(probabilities=(1, 0, 0, 0, 0), preserve_geometry=False)
        forced_lighting = light_aug.LightingAugConfig(probabilities=(0, 1, 0, 0, 0))
        for outcome in (
            self.preprocess(self.key, self.obs, train=True, lighting_aug=normal),
            self.preprocess(None, self.obs, train=False, lighting_aug=forced_lighting),
        ):
            self.assertEqual(tuple(outcome.images), KEYS)
            np.testing.assert_array_equal(outcome.state, self.obs.state)
            np.testing.assert_array_equal(outcome.tokenized_prompt, self.obs.tokenized_prompt)
            for name in KEYS:
                np.testing.assert_array_equal(outcome.images[name], self.obs.images[name])

    def test_augment_keeps_mask_robot_state_prompt_and_labels(self):
        strong = light_aug.LightingAugConfig(probabilities=(0, 0, 0, 1, 0), preserve_geometry=False)
        actions = jnp.arange(30).reshape((2, 5, 3))
        original_labels = np.asarray(actions).copy()
        before = self.obs
        result = self.preprocess(self.key, before, train=True, lighting_aug=strong)
        self.assertFalse(np.array_equal(result.images["base_0_rgb"], before.images["base_0_rgb"]))
        np.testing.assert_array_equal(result.images["right_wrist_0_rgb"][0], before.images["right_wrist_0_rgb"][0])
        np.testing.assert_array_equal(result.image_masks["right_wrist_0_rgb"], before.image_masks["right_wrist_0_rgb"])
        np.testing.assert_array_equal(result.state, before.state)
        np.testing.assert_array_equal(result.tokenized_prompt_mask, before.tokenized_prompt_mask)
        np.testing.assert_array_equal(actions, original_labels)
