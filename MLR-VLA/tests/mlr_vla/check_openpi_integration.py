"""Optional real OpenPI/Flax CPU checks for a compatible OpenPI environment."""

import dataclasses
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import light_aug
from openpi.models import model
from openpi.shared import normalize
from openpi.training import config
from openpi.training import mlr_vla

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "mlr_vla"))
import settings


@dataclasses.dataclass(frozen=True)
class LocalAssetFixture(config.DataConfigFactory):
    """Exercise binding of real OpenPI assets without a downloaded tokenizer or robot data."""

    def create(self, assets_dirs, model_config):
        return self.create_base_config(assets_dirs, model_config)


class OpenPIIntegration(unittest.TestCase):
    def test_actual_preprocess_and_static_parameter_tree(self):
        base = config.get_config("debug_pi05").model
        enhancement = light_aug.LightingAugConfig(probabilities=(1, 0, 0, 0, 0), preserve_geometry=False)
        altered = dataclasses.replace(base, lighting_aug=enhancement)
        key = jax.random.key(17)
        observations = base.fake_obs(batch_size=2)
        run = jax.jit(lambda rng, obs: model.preprocess_observation(rng, obs, train=True, lighting_aug=enhancement))
        output = run(key, observations)
        for name in output.images:
            np.testing.assert_array_equal(output.images[name], observations.images[name])
        np.testing.assert_array_equal(output.state, observations.state)
        before = nnx.eval_shape(base.create, key)
        after = nnx.eval_shape(altered.create, key)
        before_params = nnx.state(before, nnx.Param).to_pure_dict()
        after_params = nnx.state(after, nnx.Param).to_pure_dict()
        self.assertEqual(jax.tree.structure(before_params), jax.tree.structure(after_params))
        self.assertEqual([(x.shape, x.dtype) for x in jax.tree.leaves(before_params)],
                         [(x.shape, x.dtype) for x in jax.tree.leaves(after_params)])
        self.assertGreater(len(jax.tree.leaves(after_params)), 0)

    def test_derived_configuration_inherits_structural_fields(self):
        # The upstream LIBERO config here is only a local fixture. No GPU training or data loading.
        fixture = config.get_config("pi05_libero")
        base = dataclasses.replace(fixture, data=LocalAssetFixture(repo_id=fixture.data.repo_id, assets=fixture.data.assets))
        with TemporaryDirectory() as directory:
            work = Path(directory)
            stats = normalize.NormStats(mean=np.zeros(7), std=np.ones(7), q01=-np.ones(7), q99=np.ones(7))
            asset_id = base.data.assets.asset_id or base.data.repo_id
            normalize.save(work / "assets" / asset_id, {"state": stats, "actions": stats})
            cfg = mlr_vla.build_mlr_vla_config(
                base, work / "30000", work / "example_dataset", work / "assets",
                output_dir=work, exp_name="cpu_fixture",
                training=settings.validate_train_config(settings.read_yaml(settings.CONFIG_DIR / "train_config.yaml")),
                lighting=light_aug.DEFAULT_LIGHTING,
            )
            self.assertEqual(cfg.model.action_dim, base.model.action_dim)
            self.assertEqual(cfg.model.action_horizon, base.model.action_horizon)
            self.assertEqual(cfg.model.max_token_len, base.model.max_token_len)
            self.assertEqual(cfg.ema_decay, base.ema_decay)
            self.assertEqual(cfg.fsdp_devices, 4)
            self.assertEqual(cfg.num_train_steps, 6000)
            self.assertEqual(dataclasses.asdict(cfg.model)["lighting_aug"]["probabilities"], (0.30, 0.30, 0.15, 0.15, 0.10))
            self.assertEqual(cfg.data.create(cfg.assets_dirs, cfg.model).dataset_root, str(work / "example_dataset"))
            self.assertEqual(cfg.weight_loader.params_path, str(work / "30000" / "params"))
            self.assertAlmostEqual(float(cfg.lr_schedule.create()(6000)), 1e-6, places=9)

    def test_real_orbax_strict_load(self):
        import orbax.checkpoint as ocp

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "params")
            with ocp.PyTreeCheckpointer() as checkpointer:
                checkpointer.save(path, {"params": {"kernel": np.arange(4, dtype=np.float32)}})
            loader = mlr_vla.CompleteV2Weights(path)
            restored = loader.load({"kernel": jax.ShapeDtypeStruct((4,), jnp.float32)})
            np.testing.assert_array_equal(restored["kernel"], np.arange(4))
            with self.assertRaises(ValueError):
                loader.load({"kernel": jax.ShapeDtypeStruct((4,), jnp.float32),
                             "missing": jax.ShapeDtypeStruct((1,), jnp.float32)})


if __name__ == "__main__":
    unittest.main(verbosity=2)
