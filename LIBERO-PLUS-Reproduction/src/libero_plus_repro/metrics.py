"""Success-rate aggregation and relative-error verification against LIBERO-Plus CVPR 2026."""
from __future__ import annotations
import csv
import json
from pathlib import Path
from typing import Any

PERTURBATIONS = ("Camera", "Robot", "Language", "Light", "Background", "Noise", "Layout")
ALL_COLS = ("Original",) + PERTURBATIONS


def load_csv_matrix(path: Path) -> dict[str, dict[str, float]]:
    matrix: dict[str, dict[str, float]] = {}
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            model = row["Model"].strip()
            matrix[model] = {}
            for k, v in row.items():
                if k == "Model" or v is None or v.strip() == "":
                    continue
                matrix[model][k.strip()] = float(v.strip())
    return matrix


def relative_error_pct(measured: float, reference: float) -> float:
    if reference == 0:
        return 0.0 if measured == 0 else 100.0
    return abs(measured - reference) / abs(reference) * 100.0


def compute_relative_error_report(
    measured_path: Path,
    paper_original_path: Path,
    paper_public_path: Path,
    threshold_pct: float = 5.0,
) -> dict[str, Any]:
    measured = load_csv_matrix(measured_path)
    paper_orig = load_csv_matrix(paper_original_path)
    paper_pub = load_csv_matrix(paper_public_path)

    orig_rows = []
    pub_rows = []
    orig_pass = 0
    pub_pass = 0
    light_pass = 0

    for model, m_vals in measured.items():
        if model in paper_orig and "Original" in m_vals:
            ref = paper_orig[model]["Original"]
            meas = m_vals["Original"]
            abs_diff = round(meas - ref, 2)
            rel_err = round(relative_error_pct(meas, ref), 2)
            passed = rel_err <= threshold_pct
            if passed:
                orig_pass += 1
            orig_rows.append({
                "Model": model,
                "Condition": "Original",
                "Paper_Ref": ref,
                "Measured": meas,
                "Abs_Diff_pp": abs_diff,
                "Rel_Error_pct": rel_err,
                "Within_5pct": passed,
            })

        if model in paper_pub:
            for dim in PERTURBATIONS:
                if dim not in m_vals or dim not in paper_pub[model]:
                    continue
                ref = paper_pub[model][dim]
                meas = m_vals[dim]
                abs_diff = round(meas - ref, 2)
                rel_err = round(relative_error_pct(meas, ref), 2)
                passed = rel_err <= threshold_pct
                if passed:
                    pub_pass += 1
                    if dim == "Light":
                        light_pass += 1
                pub_rows.append({
                    "Model": model,
                    "Condition": dim,
                    "Paper_Ref": ref,
                    "Measured": meas,
                    "Abs_Diff_pp": abs_diff,
                    "Rel_Error_pct": rel_err,
                    "Within_5pct": passed,
                })

    avg_drops = {}
    for dim in PERTURBATIONS:
        drops = [measured[m]["Original"] - measured[m][dim] for m in measured if "Original" in measured[m] and dim in measured[m]]
        avg_drops[dim] = round(sum(drops) / len(drops), 2) if drops else 0.0

    return {
        "threshold_pct": threshold_pct,
        "original_within_threshold": orig_pass,
        "original_total": len(orig_rows),
        "perturbations_within_threshold": pub_pass,
        "perturbations_total": len(pub_rows),
        "light_within_threshold": light_pass,
        "light_total": sum(1 for r in pub_rows if r["Condition"] == "Light"),
        "average_drop_pp_by_perturbation": avg_drops,
        "original_rows": orig_rows,
        "perturbation_rows": pub_rows,
    }


def write_rows_csv(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def aggregate_episode_jsonl(jsonl_path: Path) -> dict[str, dict[str, Any]]:
    stats: dict[str, dict[str, int]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = f"{rec['model']}|{rec['suite']}|{rec['condition']}"
            bucket = stats.setdefault(key, {"total": 0, "success": 0})
            bucket["total"] += 1
            if rec.get("success"):
                bucket["success"] += 1
    summary: dict[str, dict[str, Any]] = {}
    for key, b in sorted(stats.items()):
        model, suite, cond = key.split("|")
        rate = round(b["success"] / b["total"] * 100.0, 2) if b["total"] else 0.0
        summary[key] = {
            "model": model,
            "suite": suite,
            "condition": cond,
            "success": b["success"],
            "total": b["total"],
            "success_rate_pct": rate,
        }
    return summary
