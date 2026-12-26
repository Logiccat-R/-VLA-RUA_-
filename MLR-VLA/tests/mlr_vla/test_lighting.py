import dataclasses
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import light_aug as lighting


class LightingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key = jax.random.key(42)
        cls.image = jax.random.uniform(cls.key, (24, 28, 3), minval=0.2, maxval=0.65)

    def test_chromaguard_five_controls(self):
        image = self.image
        original = np.asarray(image)
        for name, value in (("brightness", 0.5), ("saturation", 0.5), ("contrast", 1.15),
                            ("sharpness", 0.7), ("gamma", 2.0)):
            with self.subTest(name=name):
                result = np.asarray(jax.jit(lambda x: lighting.apply_chromaguard(x, **{name: value}))(image))
                self.assertGreater(float(np.abs(result - original).mean()), 0.001)
                self.assertTrue(np.isfinite(result).all())
                self.assertTrue((result >= 0).all() and (result <= 1).all())
                # The ordering of RGB channels is unchanged when hue is held fixed.
                np.testing.assert_array_equal(result.argsort(axis=-1), original.argsort(axis=-1))
        np.testing.assert_allclose(lighting.apply_chromaguard(image, brightness=0.5), image * 0.5, atol=2e-7)

    def test_warm_cold_reference_and_interpolation(self):
        image = jnp.full((5, 6, 3), 0.45)
        transform = jax.jit(lighting.apply_color_temperature)
        warm, cool = transform(image, 2700), transform(image, 9000)
        self.assertGreater(float(warm[0, 0, 0]), float(warm[0, 0, 2]))
        self.assertGreater(float(cool[0, 0, 2]), float(cool[0, 0, 0]))
        np.testing.assert_array_equal(transform(image, 6500), image)
        np.testing.assert_array_equal(transform(image, 6100, 6100), image)
        self.assertFalse(np.array_equal(transform(image, 6101), transform(image, 6100)))

    def test_spatial_effects_and_noise(self):
        image = jnp.full((41, 41, 3), 0.45)
        direction = jax.jit(lighting.apply_directional_lighting)(image, 0.0, 0.3)
        self.assertGreater(float(direction[20, 0, 0]), float(direction[20, -1, 0]))
        shadow = jax.jit(lighting.apply_shadow)(image, jnp.array([0.5, 0.5]), 24, 0.5, 0.08)
        np.testing.assert_allclose(shadow[20, 20], image[20, 20] * 0.5, atol=1e-6)
        np.testing.assert_array_equal(shadow[0, 0], image[0, 0])
        highlight = jax.jit(lighting.apply_highlight)(image, jnp.array([0.5, 0.5]), 0.4, 0.08)
        self.assertGreater(float(highlight[20, 20, 0]), float(highlight[0, 0, 0]))
        noise = jax.jit(lighting.apply_low_light_noise)(image, self.key, 0.35, 0.025)
        self.assertLess(float(noise.mean()), 0.2)
        self.assertGreater(float(noise.std()), 0.015)

    def test_sample_probabilities_and_exclusivity(self):
        keys = jax.random.split(self.key, 20000)
        scenes = jax.jit(jax.vmap(lighting.sample_scene_lighting))(keys)
        observed = np.bincount(np.asarray(scenes.mode), minlength=5) / 20000
        np.testing.assert_allclose(observed, lighting.DEFAULT_LIGHTING.probabilities, atol=0.012, rtol=0)
        self.assertTrue(np.all((scenes.brightness == 1) | (scenes.gamma == 1)))
        print("Category frequencies over 20,000 scenes:", observed.tolist())

    def test_clean_masks_independent_views_and_reproducibility(self):
        images = {name: jnp.stack([self.image, self.image]) for name in ("base", "left", "right")}
        masks = {"left": jnp.asarray([False, True])}
        clean = lighting.LightingAugConfig(probabilities=(1, 0, 0, 0, 0), preserve_geometry=False)
        clean_fn = jax.jit(lambda k: lighting.augment_multiview_images(k, images, masks, clean))
        for name, image in clean_fn(self.key).items():
            np.testing.assert_array_equal(image, images[name])
        cfg = lighting.LightingAugConfig(probabilities=(0, 0, 0, 1, 0))
        run = jax.jit(lambda k, x, m: lighting.augment_multiview_images(k, x, m, cfg))
        result = run(self.key, images, masks)
        self.assertEqual(set(images), set(result))
        np.testing.assert_array_equal(result["left"][0], images["left"][0])
        self.assertFalse(np.array_equal(result["right"][1], result["base"][1]))
        self.assertFalse(np.array_equal(result["base"][0], result["base"][1]))
        alternate = run(jax.random.key(43), images, masks)
        for name, view in result.items():
            np.testing.assert_array_equal(view, run(self.key, images, masks)[name])
            self.assertEqual(view.shape, images[name].shape)
            self.assertEqual(view.dtype, images[name].dtype)
            self.assertTrue(np.isfinite(view).all())
            self.assertTrue(np.all((view >= 0) & (view <= 1)))
        self.assertFalse(np.array_equal(alternate["base"], result["base"]))

    def test_target_kelvin_shared_and_camera_response_independent(self):
        config = lighting.LightingAugConfig(
            probabilities=(0, 0, 1, 0, 0), view_exposure_range=(1, 1), protect_quality=False,
        )
        views = {"a": self.image[None], "b": self.image[None], "c": self.image[None]}
        transform = lambda c: jax.jit(lambda k: lighting.augment_multiview_images(k, views, config=c))(self.key)
        outputs = transform(config)
        for view in ("b", "c"):
            np.testing.assert_array_equal(outputs["a"], outputs[view])
        scene_key, _ = jax.random.split(self.key)
        scene = lighting.sample_scene_lighting(jax.random.split(scene_key, 1)[0], config)
        expected = lighting.apply_color_temperature(self.image, scene.kelvin, config.reference_kelvin)
        np.testing.assert_allclose(outputs["a"][0], expected, atol=2e-6)
        modified = transform(dataclasses.replace(config, view_exposure_range=(0.8, 1.2)))
        self.assertFalse(np.array_equal(modified["a"], modified["b"]))

    def test_compound_exact_pair_and_finite_quality_guard(self):
        scene = lighting.sample_scene_lighting(self.key)._replace(
            mode=jnp.asarray(4), compound_mode=jnp.asarray(0), kelvin=jnp.asarray(3000.0),
        )
        view = lighting.sample_view_lighting(jax.random.key(18))
        altered = jax.jit(lighting.apply_compound_lighting)(self.image, scene, view)
        self.assertGreater(float(np.abs(altered - self.image).mean()), 0.005)
        bad = jnp.full_like(self.image, jnp.nan).at[0, 0, 1].set(jnp.inf)
        protected = jax.jit(lambda x, y: lighting._protect_quality(x, y, lighting.DEFAULT_LIGHTING))
        np.testing.assert_array_equal(protected(self.image, bad), self.image)
        np.testing.assert_array_equal(protected(self.image, jnp.ones_like(self.image)), (1 + self.image) / 2)
        np.testing.assert_array_equal(protected(self.image, jnp.zeros_like(self.image)), self.image / 2)

    def test_invalid_configuration_and_mask(self):
        with self.assertRaisesRegex(ValueError, "sum to one"):
            lighting.LightingAugConfig(probabilities=(1, 0, 0, 0, 0.1))
        with self.assertRaisesRegex(ValueError, "ordered pair"):
            lighting.LightingAugConfig(gamma_range=(2, 1))
        with self.assertRaisesRegex(ValueError, "mask must"):
            lighting.augment_multiview_images(self.key, {"a": self.image[None]}, {"a": jnp.ones(2)})
