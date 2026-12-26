#!/usr/bin/env python3
"""Compute success-rate drops and relative-error verification against LIBERO-Plus CVPR 2026."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from libero_plus_repro.metrics import compute_relative_error_report, write_rows_csv


def main() -> None:
    data_dir = ROOT / "data"
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    report = compute_relative_error_report(
        measured_path=data_dir / "group_reproduction_results.csv",
        paper_original_path=data_dir / "paper_table1_original.csv",
        paper_public_path=data_dir / "paper_table2_public.csv",
        threshold_pct=5.0,
    )

    write_rows_csv(report["original_rows"], logs_dir / "relative_error_table1_original.csv")
    write_rows_csv(report["perturbation_rows"], logs_dir / "relative_error_table2_public.csv")

    summary = {k: v for k, v in report.items() if not k.endswith("_rows")}
    (logs_dir / "relative_error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "=== LIBERO-Plus 复现指标与相对误差统计报告 ===",
        f"相对误差阈值: <= {summary['threshold_pct']}%",
        f"Original 标准条件达标格数: {summary['original_within_threshold']}/{summary['original_total']}",
        f"七类扰动公开集达标格数: {summary['perturbations_within_threshold']}/{summary['perturbations_total']}",
        f"Light 光照扰动达标格数: {summary['light_within_threshold']}/{summary['light_total']}",
        "",
        "各类扰动相对 Original 的十模型等权平均降幅 (pp):",
    ]
    for dim, drop in summary["average_drop_pp_by_perturbation"].items():
        lines.append(f"  - {dim:10s}: -{drop:.2f} pp")
    log_text = "\n".join(lines) + "\n"
    (logs_dir / "metrics_summary.log").write_text(log_text, encoding="utf-8")
    print(log_text)


if __name__ == "__main__":
    main()
