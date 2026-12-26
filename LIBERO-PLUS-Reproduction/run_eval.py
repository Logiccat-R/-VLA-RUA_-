#!/usr/bin/env python3
"""One-click CLI entrypoint for LIBERO-Plus 10-model + pi0.5 evaluation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from libero_plus_repro.evaluator import main

if __name__ == "__main__":
    main()
