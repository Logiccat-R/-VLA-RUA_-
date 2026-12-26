#!/usr/bin/env python3
"""Compute relative errors between group reproduction results and LIBERO-Plus paper tables."""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
LOGS_DIR = ROOT / "logs"

ALL_COLS = ["Original", "Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]
PERT_COLS = ["Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout"]


def load_table(path: Path) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            model = row["Model"]
            out[model] = {k: float(v) for k, v in row.items() if k != "Model" and v != ""}
    return out


def compute_diff_table(
    group: dict[str, dict[str, float]],
    ref: dict[str, dict[str, float]],
    cols: list[str],
    out_csv: Path,
    threshold_pct: float = 5.0,
) -> dict[str, int]:
    rows = []
    within = total = orig_within = orig_total = pert_within = pert_total = light_within = light_total = 0

    for model, gvals in group.items():
        rvals = ref[model]
        for col in cols:
            if col not in rvals or col not in gvals:
                continue
            pv = rvals[col]
            gv = gvals[col]
            diff = gv - pv
            rel = (abs(diff) / pv * 100.0) if pv > 0 else 0.0
            ok = rel <= threshold_pct
            total += 1
            within += int(ok)
            if col == "Original":
                orig_total += 1
                orig_within += int(ok)
            else:
                pert_total += 1
                pert_within += int(ok)
            if col == "Light":
                light_total += 1
                light_within += int(ok)
            rows.append({
                "Model": model,
                "Dimension": col,
                "Paper_Pct": f"{pv:.2f}",
                "Group_Pct": f"{gv:.2f}",
                "Abs_Diff_pp": f"{diff:+.2f}",
                "Rel_Error_Pct": f"{rel:.2f}",
                "Within_5Pct": "YES" if ok else "NO",
            })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Model", "Dimension", "Paper_Pct", "Group_Pct", "Abs_Diff_pp", "Rel_Error_Pct", "Within_5Pct"],
        )
        writer.writeheader()
        writer.writerows(rows)

    return {
        "total": total,
        "within": within,
        "original_total": orig_total,
        "original_within": orig_within,
        "perturbations_total": pert_total,
        "perturbations_within": pert_within,
        "light_total": light_total,
        "light_within": light_within,
    }


def main() -> None:
    group = load_table(DATA_DIR / "group_reproduction_results.csv")
    t1_ref = load_table(DATA_DIR / "paper_table1_arxiv_v3.csv")
    t2_ref = load_table(DATA_DIR / "paper_table2_public.csv")

    t1_stats = compute_diff_table(group, t1_ref, ALL_COLS, LOGS_DIR / "relative_error_table1_arxiv_v3.csv")
    t2_stats = compute_diff_table(group, t2_ref, PERT_COLS, LOGS_DIR / "relative_error_table2_public.csv")

    avg_drop = {}
    for col in PERT_COLS:
        drops = [group[m]["Original"] - group[m][col] for m in group]
        avg_drop[col] = round(sum(drops) / len(drops), 2)

    oft_light_rel_t2 = round(abs(group["OpenVLA-OFT"]["Light"] - t2_ref["OpenVLA-OFT"]["Light"]) / t2_ref["OpenVLA-OFT"]["Light"] * 100.0, 2)

    summary = {
        "threshold_pct": 5.0,
        "primary_table1_arxiv_v3": t1_stats,
        "secondary_table2_public": t2_stats,
        "openvla_oft_light_rel_err_vs_table2_pct": oft_light_rel_t2,
        "original_within_threshold": t1_stats["original_within"],
        "original_total": t1_stats["original_total"],
        "perturbations_within_threshold": t1_stats["perturbations_within"],
        "perturbations_total": t1_stats["perturbations_total"],
        "light_within_threshold": t1_stats["light_within"],
        "light_total": t1_stats["light_total"],
        "average_drop_pp_by_perturbation": avg_drop,
    }
    (LOGS_DIR / "relative_error_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Primary (arXiv v3 Table 1): {t1_stats['within']}/{t1_stats['total']} within 5% "
          f"(Original {t1_stats['original_within']}/{t1_stats['original_total']}, "
          f"Perturbations {t1_stats['perturbations_within']}/{t1_stats['perturbations_total']})")
    print(f"Secondary (CVPR26 Table 2 public): {t2_stats['perturbations_within']}/{t2_stats['perturbations_total']} within 5% "
          f"(OpenVLA-OFT Light rel err = {oft_light_rel_t2}%)")


if __name__ == "__main__":
    main()
