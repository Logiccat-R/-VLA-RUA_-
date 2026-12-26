"""Generate editable SVG flow diagrams for the course presentation."""

from html import escape
from pathlib import Path

OUT = Path(__file__).resolve().parents[2] / "outputs" / "figures"
DIAGRAMS = {
    "method_pipeline": (
        "MLR-VLA | Training pipeline",
        "X-Trainer bimanual peg-and-socket task",
        (("V2 30K checkpoint", "Reuse robot-specific weights", "Warm-start a fresh optimizer"),
         ("Demonstration observations", "RGB views + state + instruction", "Retain V2 normalization"),
         ("Lighting augmentation", "Sample one scene per item", "Apply camera-specific responses"),
         ("Pi 0.5 full fine-tuning", "Original flow-matching objective", "Action supervision unchanged"),
         ("Offline comparison", "Fixed noise and matching trajectories", "Normal and perturbed action error"),
         ("Policy checkpoint", "Existing V2 WebSocket interface", "Physical trials require on-site evaluation")),
    ),
    "training_comparison": (
        "OpenPI and MLR-VLA | Training inputs",
        "Both paths lead to the same Pi 0.5 action model",
        (("OpenPI", "Resize and optional geometry", "Default ColorJitter"),
         ("MLR-VLA", "Resize and optional geometry", "Scene-coherent lighting mixture"),
         ("Shared objective", "Sample action noise and time", "Regress the flow-matching target"),
         ("Shared inference", "Deterministic image preprocessing", "Generate action chunks")),
    ),
    "lighting_dimensions": (
        "MLR-VLA | Lighting mixture",
        "One category per sample; probabilities are the initial experimental settings",
        (("30% | Normal", "Keep lighting as recorded", "Optional geometry still applies"),
         ("30% | Intensity", "Fixed hue; saturation and contrast", "Sharpness plus value or gamma"),
         ("15% | Temperature", "2700–9000 K Planckian illuminant", "Reference-relative linear RGB"),
         ("15% | Spatial", "Direction, shadow, highlight or", "darkening with sensor noise"),
         ("10% | Compound", "Apply two lighting categories", "Attenuate both perturbations"),
         ("Pixel quality", "Check finite values and clipping", "Blend once, then preserve original")),
    ),
    "multiview_mechanism": (
        "MLR-VLA | Multi-camera augmentation",
        "Scene parameters are shared explicitly; view responses are sampled independently",
        (("Sample PRNG", "Independent scene per batch item", "Step-dependent training RNG"),
         ("Shared scene", "Category, intensity, temperature", "Spatial and compound selection"),
         ("Base camera", "Independent exposure response", "Independent shadow/highlight center"),
         ("Left wrist", "Independent exposure response", "Independent noise key"),
         ("Right wrist", "Independent exposure response", "Invalid camera entries are preserved")),
    ),
    "server_workflow": (
        "MLR-VLA | Server validation workflow",
        "Planned server stages | GPU training and physical experiments pending",
        (("Preflight", "Resolve V2 config and metadata", "Check JAX, GPUs and persistent disk"),
         ("Smoke run", "75 updates with real V2 inputs", "Validate weight load and checkpoint"),
         ("Formal run", "Fresh V2 warm start", "6,000 updates; numbered checkpoints"),
         ("Offline evaluation", "Held-out trajectories", "Common lighting settings and noise"),
         ("Deploy and dry-run", "Validate finite action chunks", "Use the original V2 interface"),
         ("Physical evaluation", "Repeat lighting conditions", "Log insertion outcomes on site")),
    ),
}


def render(name, title, subtitle, boxes):
    size = 420
    spacing = 46
    x0, y0 = 55, 170
    width, height = 1440, 645
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        '<rect width="1440" height="645" fill="#edf3f7"/>',
        '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#4c7893"/></marker></defs>',
        '<g font-family="Inter, Arial, sans-serif">',
        f'<text x="55" y="69" fill="#142f44" font-size="42" font-weight="700">{escape(title)}</text>',
        f'<text x="56" y="109" fill="#36596e" font-size="22">{escape(subtitle)}</text>',
    ]
    positions = [(x0 + i % 3 * (size + spacing), y0 + i // 3 * 218) for i in range(len(boxes))]
    if name in ("method_pipeline", "server_workflow"):
        for i, (x, y) in enumerate(positions[:-1]):
            nx, ny = positions[i + 1]
            edge = (f"M {x + size} {y + 75} H {nx - 9}" if y == ny else
                    f"M {x + size / 2} {y + 158} V {y + 187} H {nx + size / 2} V {ny - 9}")
            svg.append(f'<path d="{edge}" fill="none" stroke="#4c7893" stroke-width="3" marker-end="url(#arrow)"/>')
    if name == "multiview_mechanism":
        positions = [(55, 170), (521, 170), (55, 401), (521, 401), (987, 401)]
        svg.extend((
            '<path d="M 475 245 H 512" fill="none" stroke="#4c7893" stroke-width="3" marker-end="url(#arrow)"/>',
            '<path d="M 731 325 V 390" fill="none" stroke="#4c7893" stroke-width="3" marker-end="url(#arrow)"/>',
            '<path d="M 731 357 H 265 V 390 M 731 357 H 1197 V 390" fill="none" stroke="#4c7893" stroke-width="3" marker-end="url(#arrow)"/>',
        ))
    if name == "training_comparison":
        positions = [(55, 170), (521, 170), (521, 401), (987, 401)]
        svg.extend((
            '<path d="M 265 325 V 363 H 731 V 390" fill="none" stroke="#4c7893" stroke-width="3" marker-end="url(#arrow)"/>',
            '<path d="M 731 325 V 390 M 941 477 H 978" fill="none" stroke="#4c7893" stroke-width="3" marker-end="url(#arrow)"/>',
        ))
    for i, ((x, y), (heading, first, second)) in enumerate(zip(positions, boxes, strict=True)):
        header = "#175e70" if i % 3 != 2 else "#23496b"
        svg.extend([
            f'<rect x="{x}" y="{y}" width="{size}" height="155" rx="14" fill="white" stroke="#b1c5d1" stroke-width="2"/>',
            f'<text x="{x+24}" y="{y+48}" fill="{header}" font-size="26" font-weight="700">{escape(heading)}</text>',
            f'<text x="{x+24}" y="{y+91}" fill="#243d4f" font-size="19">{escape(first)}</text>',
            f'<text x="{x+24}" y="{y+120}" fill="#243d4f" font-size="19">{escape(second)}</text>',
        ])
    svg.extend(['<path d="M55 601 H1385" stroke="#b1c5d1"/>', '</g></svg>'])
    (OUT / f"{name}.svg").write_text("\n".join(svg), encoding="utf-8")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for file, items in DIAGRAMS.items():
        render(file, *items)
