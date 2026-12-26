"""Training-only, scene-coherent RGB illumination augmentation for OpenPI."""

from collections.abc import Mapping
import dataclasses
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class LightingAugConfig:
    """Static configuration used by the JIT-compiled observation preprocessor."""

    probabilities: tuple[float, ...] = (0.30, 0.30, 0.15, 0.15, 0.10)
    preserve_geometry: bool = True
    brightness_range: tuple[float, float] = (0.2, 3.0)
    saturation_range: tuple[float, float] = (0.2, 3.0)
    contrast_range: tuple[float, float] = (0.8, 1.2)
    sharpness_range: tuple[float, float] = (0.7, 1.3)
    gamma_range: tuple[float, float] = (0.5, 2.0)
    temperature_range: tuple[float, float] = (2700.0, 9000.0)
    reference_kelvin: float = 6500.0
    temperature_strength: float = 0.65
    angle_range_degrees: tuple[float, float] = (0.0, 360.0)
    directional_range: tuple[float, float] = (0.3, 1.8)
    opacity_range: tuple[float, float] = (0.15, 0.65)
    softness_range: tuple[float, float] = (0.02, 0.15)
    highlight_range: tuple[float, float] = (0.1, 0.4)
    highlight_radius_range: tuple[float, float] = (0.05, 0.2)
    noise_sigma_range: tuple[float, float] = (0.005, 0.025)
    low_light_gain_range: tuple[float, float] = (0.35, 0.7)
    view_exposure_range: tuple[float, float] = (0.94, 1.06)
    compound_strength: float = 0.55
    protect_quality: bool = True
    min_mean: float = 0.035
    max_mean: float = 0.965
    max_clipped_fraction: float = 0.65

    def __post_init__(self):
        for field in dataclasses.fields(self):
            name = field.name
            value = getattr(self, name)
            if name.endswith(("_range", "_range_degrees")) or name == "probabilities":
                value = tuple(value)
                object.__setattr__(self, name, value)
                if not all(math.isfinite(v) and v >= 0 for v in value):
                    raise ValueError(f"{name} must contain finite nonnegative values")
                if name != "probabilities" and (len(value) != 2 or value[0] > value[1]):
                    raise ValueError(f"{name} must be an ordered pair")
        if len(self.probabilities) != 5 or not math.isclose(sum(self.probabilities), 1.0, abs_tol=1e-8):
            raise ValueError("Five lighting probabilities must sum to one")
        if not 2700 <= self.temperature_range[0] <= self.temperature_range[1] <= 9000:
            raise ValueError("The temperature range must be inside the 2700–9000 K lookup table")
        if not 2700 <= self.reference_kelvin <= 9000:
            raise ValueError("reference_kelvin must be inside the 2700–9000 K lookup table")
        if min(self.gamma_range[0], self.softness_range[0], self.highlight_radius_range[0]) <= 0:
            raise ValueError("Gamma, shadow softness and highlight radius must be positive")
        if not 0 <= self.min_mean < self.max_mean <= 1:
            raise ValueError("Mean quality limits must be ordered inside [0, 1]")
        fractions = (
            self.max_clipped_fraction, self.compound_strength, self.temperature_strength,
            self.opacity_range[1], self.highlight_range[1], self.low_light_gain_range[1],
        )
        if not all(0 <= value <= 1 for value in fractions):
            raise ValueError("Blend, opacity, quality and low-light settings must be inside [0, 1]")


DEFAULT_LIGHTING = LightingAugConfig()


class SceneLighting(NamedTuple):
    mode: jax.Array
    brightness: jax.Array
    saturation: jax.Array
    contrast: jax.Array
    sharpness: jax.Array
    gamma: jax.Array
    kelvin: jax.Array
    angle: jax.Array
    directional_gain: jax.Array
    opacity: jax.Array
    softness: jax.Array
    highlight: jax.Array
    radius: jax.Array
    noise_sigma: jax.Array
    dark_gain: jax.Array
    spatial_mode: jax.Array
    compound_mode: jax.Array


def sample_scene_lighting(key: jax.Array, config: LightingAugConfig = DEFAULT_LIGHTING) -> SceneLighting:
    """Sample a scene once. All views receive this same scene record."""
    choice, effects, exposure_mode, spatial, compound = jax.random.split(key, 5)
    # The last boundary is implicit, including when its probability is zero.
    boundaries = jnp.cumsum(jnp.asarray(config.probabilities, dtype=jnp.float32)).at[-1].set(1.0)
    mode = jnp.sum(jax.random.uniform(choice) >= boundaries)
    ranges = jnp.asarray((
        config.brightness_range, config.saturation_range, config.contrast_range,
        config.sharpness_range, config.gamma_range, config.temperature_range,
        config.angle_range_degrees, config.directional_range, config.opacity_range,
        config.softness_range, config.highlight_range, config.highlight_radius_range,
        config.noise_sigma_range, config.low_light_gain_range,
    ), dtype=jnp.float32)
    factors = ranges[:, 0] + jax.random.uniform(effects, (len(ranges),)) * (ranges[:, 1] - ranges[:, 0])
    # Select either HSV Value scaling or gamma. Extremes never stack.
    use_gamma = jax.random.bernoulli(exposure_mode)
    factors = factors.at[0].set(jnp.where(use_gamma, 1, factors[0]))
    factors = factors.at[4].set(jnp.where(use_gamma, factors[4], 1))
    return SceneLighting(mode, *factors, jax.random.randint(spatial, (), 0, 4), jax.random.randint(compound, (), 0, 3))


def rgb_exposure(image, gain):
    """Scale RGB channels together and retain their ratios in highlights."""
    scaled = image * gain
    return scaled / jnp.maximum(1, jnp.max(scaled, axis=-1, keepdims=True))


def apply_chromaguard(image, *, brightness=1.0, saturation=1.0, contrast=1.0, sharpness=1.0, gamma=1.0):
    """Adjust HSV value/saturation at fixed hue, without a second exposure operator."""
    value = jnp.max(image, axis=-1, keepdims=True)
    minimum = jnp.min(image, axis=-1, keepdims=True)
    chroma = value - minimum
    hue_profile = (image - minimum) / jnp.maximum(chroma, 1e-7)
    new_saturation = jnp.clip(chroma / jnp.maximum(value, 1e-7) * saturation, 0, 1)
    mean = jnp.mean(value)
    new_value = jnp.clip(mean + contrast * (value - mean), 0, 1)
    padded = jnp.pad(new_value, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blurred = jax.lax.reduce_window(padded, 0.0, jax.lax.add, (3, 3, 1), (1, 1, 1), "VALID") / 9
    new_value = jnp.clip(blurred + sharpness * (new_value - blurred), 0, 1)
    new_value = jnp.clip(brightness * jnp.power(new_value, gamma), 0, 1)
    return new_value * (1 - new_saturation * (1 - hue_profile))


# Planckian white points from the Kang et al. (2002) xy approximation,
# converted at Y=1 to linear sRGB. Intermediate temperatures use JAX interpolation.
_TEMPERATURES = (2700, 3000, 3500, 4000, 4500, 5000, 5500, 6000, 6500, 7000, 7500, 8000, 8500, 9000)
_WHITE_POINTS = (
    (1.9293862, 0.8050670, 0.1929552),
    (1.7666930, 0.8454079, 0.2726303),
    (1.5634955, 0.8924797, 0.4049623),
    (1.4147407, 0.9237571, 0.5333728),
    (1.3002456, 0.9456978, 0.6533461),
    (1.2122960, 0.9607892, 0.7629662),
    (1.1431614, 0.9712796, 0.8627355),
    (1.0877733, 0.9786216, 0.9531939),
    (1.0426302, 0.9837825, 1.0350765),
    (1.0052747, 0.9874127, 1.1091793),
    (0.9739482, 0.9899557, 1.1762892),
    (0.9473674, 0.9917185, 1.2371469),
    (0.9245785, 0.9929160, 1.2924309),
    (0.9048600, 0.9937014, 1.3427526),
)


def _white_point(kelvin):
    table = jnp.asarray(_WHITE_POINTS)
    return jax.vmap(lambda channel: jnp.interp(kelvin, jnp.asarray(_TEMPERATURES), channel))(table.T)


def apply_color_temperature(image, kelvin, reference_kelvin=6500.0, strength=0.65):
    """Apply reference-relative Planckian gains in linear-light RGB."""
    gain = (_white_point(kelvin) / _white_point(reference_kelvin)) ** strength
    gain /= jnp.dot(gain, jnp.asarray((0.2126, 0.7152, 0.0722)))
    linear = jnp.where(image <= 0.04045, image / 12.92, ((image + 0.055) / 1.055) ** 2.4)
    linear = rgb_exposure(linear * gain, 1.0)
    rgb = jnp.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
    return jnp.where(kelvin == reference_kelvin, image, jnp.clip(rgb, 0, 1))


def _grid(image):
    height, width, _ = image.shape
    x = (jnp.arange(width)[None, :, None] + 0.5) / width
    y = (jnp.arange(height)[:, None, None] + 0.5) / width
    return x, y, height / width


def apply_directional_lighting(image, angle_degrees, gain):
    x, y, aspect = _grid(image)
    angle = jnp.deg2rad(angle_degrees)
    horizontal, vertical = jnp.cos(angle), jnp.sin(angle)
    offset = (x - 0.5) * horizontal + (y - aspect / 2) * vertical
    span = jnp.abs(horizontal) + aspect * jnp.abs(vertical)
    return rgb_exposure(image, 1 + (gain - 1) * jnp.clip(0.5 + offset / span, 0, 1))


def apply_shadow(image, center, angle_degrees, opacity, softness):
    x, y, aspect = _grid(image)
    dx, dy = x - center[0], y - center[1] * aspect
    angle = jnp.deg2rad(angle_degrees)
    along = dx * jnp.cos(angle) + dy * jnp.sin(angle)
    across = -dx * jnp.sin(angle) + dy * jnp.cos(angle)
    elliptical_distance = jnp.sqrt(along**2 + (1.8 * across)**2)
    edge = jnp.clip((0.26 + softness / 2 - elliptical_distance) / softness, 0, 1)
    mask = edge**2 * (3 - 2 * edge)
    return image * (1 - opacity * mask)


def apply_highlight(image, center, strength, radius):
    x, y, aspect = _grid(image)
    distance_sq = (x - center[0])**2 + (y - center[1] * aspect)**2
    alpha = strength * jnp.exp(-0.5 * distance_sq / radius**2)
    return image + (1 - image) * alpha


def apply_low_light_noise(image, key, dark_gain, sigma):
    dark = image * dark_gain
    noise = jax.random.normal(key, image.shape, dtype=image.dtype)
    return jnp.clip(dark + sigma * noise, 0, 1)


def _protect_quality(original, augmented, config):
    reference = jnp.clip(jnp.nan_to_num(original, nan=0.0), 0, 1)
    if not config.protect_quality:
        return jnp.where(jnp.isfinite(augmented), jnp.clip(augmented, 0, 1), reference)

    def acceptable(image):
        clipped = jnp.mean((image <= 0.01) | (image >= 0.99))
        mean = jnp.mean(image)
        return (
            jnp.all(jnp.isfinite(image))
            & (mean >= config.min_mean)
            & (mean <= config.max_mean)
            & (clipped <= config.max_clipped_fraction)
        )

    finite_augmented = jnp.where(jnp.isfinite(augmented), jnp.clip(augmented, 0, 1), reference)
    # Try one attenuated blend, then fall back. Never resample in a loop.
    blend = (finite_augmented + reference) / 2
    return jnp.where(acceptable(augmented), finite_augmented, jnp.where(acceptable(blend), blend, reference))


def _apply_intensity(image, scene):
    return apply_chromaguard(
        image, brightness=scene.brightness, saturation=scene.saturation,
        contrast=scene.contrast, sharpness=scene.sharpness, gamma=scene.gamma,
    )


def _apply_temperature(image, scene, config):
    return apply_color_temperature(image, scene.kelvin, config.reference_kelvin, config.temperature_strength)


class ViewLighting(NamedTuple):
    exposure: jax.Array
    shadow_center: jax.Array
    highlight_center: jax.Array
    angle_offset: jax.Array
    noise_key: jax.Array


def sample_view_lighting(key, config=DEFAULT_LIGHTING):
    response, noise = jax.random.split(key)
    draw = jax.random.uniform(response, (6,))
    low, high = config.view_exposure_range
    return ViewLighting(
        low + draw[0] * (high - low), 0.15 + 0.7 * draw[1:3], 0.15 + 0.7 * draw[3:5],
        (draw[5] - 0.5) * 12, noise,
    )


def _apply_spatial(image, scene, view, mode):
    angle = scene.angle + view.angle_offset
    return jax.lax.switch(mode, (
        lambda x: apply_directional_lighting(x, angle, scene.directional_gain),
        lambda x: apply_shadow(x, view.shadow_center, angle, scene.opacity, scene.softness),
        lambda x: apply_highlight(x, view.highlight_center, scene.highlight, scene.radius),
        lambda x: apply_low_light_noise(x, view.noise_key, scene.dark_gain, scene.noise_sigma),
    ), image)


def apply_compound_lighting(image, scene, view, config=DEFAULT_LIGHTING):
    """Compose exactly two of intensity, temperature and spatial illumination."""
    def soften(before, after):
        return before + config.compound_strength * (after - before)

    def intensity(x):
        return soften(x, _apply_intensity(x, scene))

    def temperature(x):
        return soften(x, _apply_temperature(x, scene, config))

    def spatial(x):
        # The low-light noise mode includes darkening. Keep it out of combinations.
        return soften(x, _apply_spatial(x, scene, view, scene.spatial_mode % 3))

    return jax.lax.switch(scene.compound_mode, (
        lambda x: temperature(intensity(x)),
        lambda x: spatial(intensity(x)),
        lambda x: spatial(temperature(x)),
    ), image)


def apply_scene_lighting(image, scene, view, config=DEFAULT_LIGHTING):
    """Apply a sampled scene to a [0, 1] floating RGB image."""
    def perturb(x):
        result = jax.lax.switch(scene.mode - 1, (
            lambda rgb: _apply_intensity(rgb, scene),
            lambda rgb: _apply_temperature(rgb, scene, config),
            lambda rgb: _apply_spatial(rgb, scene, view, scene.spatial_mode),
            lambda rgb: apply_compound_lighting(rgb, scene, view, config),
        ), x)
        return _protect_quality(x, rgb_exposure(result, view.exposure), config)

    return jax.lax.cond(scene.mode == 0, lambda x: x, perturb, image)


def augment_multiview_images(
    key: jax.Array,
    images: Mapping[str, jax.Array],
    image_masks: Mapping[str, jax.Array] | None = None,
    config: LightingAugConfig = DEFAULT_LIGHTING,
) -> dict[str, jax.Array]:
    """Augment [B,H,W,3] float RGB views in [0,1]. Preserve invalid views."""
    if not images:
        return {}
    image_masks = {} if image_masks is None else image_masks
    first = next(iter(images.values()))
    batch = first.shape[0]
    scene_key, view_key = jax.random.split(key)
    scenes = jax.vmap(lambda k: sample_scene_lighting(k, config))(jax.random.split(scene_key, batch))

    def apply(image, scene, key):
        return apply_scene_lighting(image, scene, sample_view_lighting(key, config), config)

    output = {}
    for index, (name, image) in enumerate(images.items()):
        if image.ndim != 4 or image.shape[0] != batch or image.shape[-1] != 3:
            raise ValueError(f"{name} must be [B,H,W,3] with the common batch size")
        if not jnp.issubdtype(image.dtype, jnp.floating):
            raise TypeError(f"{name} must contain floating point RGB values")
        mask = jnp.asarray(image_masks.get(name, jnp.ones(batch, dtype=jnp.bool_)), dtype=jnp.bool_)
        if mask.shape != (batch,):
            raise ValueError(f"{name} mask must have shape ({batch},)")
        per_view = jax.random.split(jax.random.fold_in(view_key, index), batch)
        result = jax.vmap(apply)(image.astype(jnp.float32), scenes, per_view).astype(image.dtype)
        output[name] = jnp.where(mask[:, None, None, None], result, image)
    return output
