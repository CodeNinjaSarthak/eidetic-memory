#!/usr/bin/env python3
"""CLI wrapper for running LoCoMo QA experiments."""

import sys
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
_eval_src = _repo_root / "eval" / "src"
if str(_eval_src) not in sys.path:
    sys.path.insert(0, str(_eval_src))

from eval.run_qa_experiment import main

if __name__ == "__main__":
    main()
