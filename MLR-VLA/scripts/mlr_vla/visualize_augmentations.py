"""Render actual MLR-VLA transforms for still RGB images or bundled synthetic scenes."""

import argparse
import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from evaluate_robustness import CONDITIONS
from evaluate_robustness import perturb
from openpi.models import light_aug
import settings

LABELS = ("Original", "Low intensity", "High intensity", "Warm light", "Cold light", "Directional", "Shadow",
          "Highlight", "Compound")


def font(size):
    for path in ("DejaVuSans.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def synthetic(index, seed):
    """A schematic RGB test card with narrow edges and colored plug/socket parts."""
    w, h = 640, 400
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    rng = np.random.default_rng(seed + index)
    v = 139 + 46 * x + 32 * y + rng.normal(0, 1.4, (h, w))
    image = Image.fromarray(np.uint8(np.clip(v[..., None] + np.array([10, 7, 0]), 0, 255)))
    draw = ImageDraw.Draw(image)
    delta = index * 19
    draw.polygon([(65, 102), (550, 90), (605, 342), (32, 365)], fill="#d7d5c8", outline="#7b8489", width=3)
    draw.line([(48, 284), (577, 268)], fill="#a8a79d", width=2)
    draw.rounded_rectangle((160 + delta, 166, 212 + delta, 277), 16, fill="#289ec7", outline="#125374", width=4)
    draw.ellipse((160 + delta, 153, 212 + delta, 180), fill="#59c8e6", outline="#166080", width=3)
    draw.ellipse((172 + delta, 159, 200 + delta, 173), fill="#162f3e", outline="#0d546d", width=2)
    draw.rounded_rectangle((394 - delta, 162, 425 - delta, 265), 9, fill="#ed9c3c", outline="#9c511a", width=3)
    draw.line((402 - delta, 170, 402 - delta, 257), fill="#ffd47f", width=5)
    for x0 in (125 + delta, 432 - delta):
        draw.polygon([(x0-40, 50), (x0+23, 54), (x0+69, 128), (x0+37, 144)], fill="#e2e9ef", outline="#4a6178", width=4)
        draw.line([(x0+38, 133), (x0+12, 177), (x0+26, 201)], fill="#253c52", width=8)
        draw.line([(x0+52, 133), (x0+67, 169), (x0+46, 194)], fill="#253c52", width=8)
    return image


def to_pil(image):
    return Image.fromarray(np.asarray(jnp.rint(jnp.clip(image, 0, 1) * 255), dtype=np.uint8))


def board(images, labels, title, subtitle, path, cols=3):
    cell_w, cell_h = 512, 344
    pad, header = 34, 117
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (pad * 2 + cols * (cell_w + 16) - 16, header + rows * (cell_h + 16) + pad), "#edf2f6")
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 24), title, font=font(37), fill="#122b40")
    draw.text((pad, 72), subtitle, font=font(19), fill="#35566e")
    for i, (image, label) in enumerate(zip(images, labels, strict=True)):
        x, y = pad + i % cols * (cell_w + 16), header + i // cols * (cell_h + 16)
        draw.rounded_rectangle((x, y, x + cell_w, y + cell_h), radius=9, fill="white", outline="#cad9e4", width=2)
        draw.text((x + 14, y + 10), label, font=font(20), fill="#122b40")
        view = ImageOps.contain(image, (cell_w - 24, cell_h - 52))
        canvas.paste(view, (x + (cell_w - view.width) // 2, y + 43))
    canvas.save(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", help="Repeat once for each authorized camera image")
    parser.add_argument("--output", type=Path, default=settings.ROOT / "outputs" / "augmentation_samples")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--intensity", type=float, help="Override the low-light multiplier")
    parser.add_argument("--kelvin", type=float, help="Override the warm-light target")
    parser.add_argument("--shadow-angle", type=float)
    args = parser.parse_args(argv)
    if args.intensity is not None and not 0 < args.intensity <= 3:
        parser.error("--intensity must be in (0, 3]")
    if args.kelvin is not None and not 2700 <= args.kelvin <= 9000:
        parser.error("--kelvin must be within 2700–9000")
    experiment = settings.read_yaml(settings.CONFIG_DIR / "evaluation_config.yaml")
    for name, value in (("low_gain", args.intensity), ("warm_kelvin", args.kelvin), ("shadow_degrees", args.shadow_angle)):
        if value is not None:
            experiment[name] = value
    config = light_aug.LightingAugConfig(**settings.read_yaml(settings.CONFIG_DIR / "lighting_config.yaml"))
    label = "User-supplied RGB images" if args.input else "Synthetic Demo"
    images = [ImageOps.exif_transpose(Image.open(path)).convert("RGB") for path in args.input] if args.input else [
        synthetic(i, args.seed) for i in range(3)
    ]
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    scene_key, view_key = jax.random.split(jax.random.key(args.seed))
    scene = light_aug.sample_scene_lighting(scene_key, config)._replace(
        mode=jnp.asarray(4), compound_mode=jnp.asarray(2), spatial_mode=jnp.asarray(1),
        kelvin=jnp.asarray(experiment["warm_kelvin"]), opacity=jnp.asarray(experiment["shadow_opacity"]),
        angle=jnp.asarray(experiment["shadow_degrees"]),
    )
    paired, names, parameters = [], [], []
    sample_transforms = {name: jax.jit(lambda x, condition=name: perturb(x, condition, experiment)) for name in CONDITIONS}
    camera_transform = jax.jit(lambda image, view: light_aug.apply_scene_lighting(image, scene, view, config))
    for index, image in enumerate(images):
        rgb = jnp.asarray(np.asarray(image), dtype=jnp.float32) / 255
        variants = []
        for name in CONDITIONS:
            result = to_pil(sample_transforms[name](rgb))
            result.save(output / f"camera_{index+1:02d}_{name}.png")
            variants.append(result)
        board(variants, LABELS, "MLR-VLA illumination examples", f"{label} | Camera {index+1} | Seed {args.seed}",
              output / f"camera_{index+1:02d}_comparison.png")
        view = light_aug.sample_view_lighting(jax.random.fold_in(view_key, index), config)
        altered = to_pil(camera_transform(rgb, view))
        altered.save(output / f"camera_{index+1:02d}_shared_scene.png")
        paired.extend((image, altered))
        names.extend((f"Camera {index+1} | original", f"Camera {index+1} | shared scene"))
        parameters.append({
            "camera": index + 1, "exposure": float(view.exposure), "shadow_center": view.shadow_center.tolist(),
            "angle_offset": float(view.angle_offset),
        })
    board(paired, names, "Shared illumination across cameras",
          f"{label} | {float(scene.kelvin):.0f} K + local shadow | Per-camera exposure and shadow center",
          output / "multiview.png", cols=2)
    settings.write_json(output / "parameters.json", {
        "source": label, "seed": args.seed, "conditions": experiment, "config": dataclasses.asdict(config),
        "shared_scene": {name: np.asarray(value).tolist() for name, value in scene._asdict().items()},
        "views": parameters,
    })
    print(f"Generated {len(images)} camera comparisons in {output}")


if __name__ == "__main__":
    main()
