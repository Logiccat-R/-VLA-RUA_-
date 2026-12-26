#!/usr/bin/env python3
"""One-click verification script for LIBERO-PLUS-Reproduction, MLR-VLA, and Light-RUA."""
from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run_step(title: str, cmd: list[str], cwd: Path) -> tuple[bool, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    output = (proc.stdout or "") + (proc.stderr or "")
    ok = proc.returncode == 0
    header = f"[{ 'PASS' if ok else 'FAIL' }] {title}"
    return ok, f"{header}\n$ {' '.join(cmd)}\n{output.strip()}\n"


def check_syntax() -> tuple[bool, str]:
    py_files = [
        p for p in ROOT.rglob("*.py")
        if "__pycache__" not in p.parts and ".venv" not in p.parts
    ]
    errors = []
    for pf in sorted(py_files):
        try:
            py_compile.compile(str(pf), doraise=True)
        except Exception as exc:
            errors.append(f"{pf}: {exc}")
    ok = len(errors) == 0
    msg = f"[{'PASS' if ok else 'FAIL'}] Python syntax check ({len(py_files)} files)"
    if errors:
        msg += "\n" + "\n".join(errors)
    return ok, msg + "\n"


def main() -> int:
    logs_dir = ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[bool, str]] = []
    results.append(check_syntax())

    libero_dir = ROOT / "LIBERO-PLUS-Reproduction"
    rua_dir = ROOT / "Light-RUA"

    results.append(run_step(
        "LIBERO-PLUS-Reproduction unit tests",
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=libero_dir,
    ))
    results.append(run_step(
        "LIBERO-PLUS-Reproduction metrics & relative-error computation",
        [sys.executable, "scripts/compute_metrics.py"],
        cwd=libero_dir,
    ))
    results.append(run_step(
        "LIBERO-PLUS-Reproduction 11-model x 4-suite x 8-condition pipeline check",
        [
            sys.executable, "run_eval.py",
            "--models", "all", "--suites", "all", "--conditions", "all",
            "--tasks-per-suite", "1", "--trials-per-task", "1",
            "--seed", "7", "--no-resume", "--dry-run",
            "--output-log", "logs/pipeline_validation.jsonl",
        ],
        cwd=libero_dir,
    ))
    results.append(run_step(
        "Light-RUA unit tests",
        [sys.executable, "-m", "unittest", "-v"],
        cwd=rua_dir,
    ))
    results.append(run_step(
        "Light-RUA decision trace execution",
        [sys.executable, "light_rua.py", "--backend", "demo", "--seed", "42", "--output", "outputs/decision_trace.json"],
        cwd=rua_dir,
    ))

    full_log = "\n".join(text for _, text in results)
    (logs_dir / "run_checks.log").write_text(full_log, encoding="utf-8")
    print(full_log)

    passed = sum(1 for ok, _ in results if ok)
    print(f"Summary: {passed}/{len(results)} checks passed.")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
