"""Real NNX static-configuration sanity check without importing Torch or model weights."""

import dataclasses

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.models import light_aug


class StaticConfigProbe(nnx.Module):
    def __init__(self, config, rngs):
        self.lighting_aug = config
        self.layer = nnx.Linear(3, 2, rngs=rngs)

    def __call__(self, rng, image):
        if self.lighting_aug is not None:
            image = light_aug.augment_multiview_images(rng, {"probe": image}, config=self.lighting_aug)["probe"]
        return self.layer(image)


def main():
    key = jax.random.key(42)
    example = jnp.ones((2, 12, 12, 3), dtype=jnp.float32) * 0.5
    clean = StaticConfigProbe(None, nnx.Rngs(key))
    configuration = dataclasses.replace(light_aug.DEFAULT_LIGHTING, probabilities=(0, 0, 1, 0, 0))
    enabled = StaticConfigProbe(configuration, nnx.Rngs(key))
    clean_parameters = nnx.state(clean, nnx.Param).to_pure_dict()
    enabled_parameters = nnx.state(enabled, nnx.Param).to_pure_dict()
    assert jax.tree.structure(clean_parameters) == jax.tree.structure(enabled_parameters)
    for first, second in zip(jax.tree.leaves(clean_parameters), jax.tree.leaves(enabled_parameters), strict=True):
        np.testing.assert_array_equal(first, second)
    graph, state = nnx.split(enabled)
    rebuilt = nnx.merge(graph, state)
    assert rebuilt.lighting_aug == configuration
    compile_and_run = nnx.jit(lambda module, k, x: module(k, x))
    result = compile_and_run(rebuilt, key, example)
    assert result.shape == (2, 12, 12, 2)
    assert np.isfinite(np.asarray(result)).all()
    print("PASS: static lighting config survives NNX split/merge and JIT with actual augmentation.")
    print("PASS: enabling static config leaves NNX probe parameter paths, shapes and values identical.")


if __name__ == "__main__":
    main()
