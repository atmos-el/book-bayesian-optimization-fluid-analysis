#!/usr/bin/env python3
"""Minimal example that runs one static-mixer case."""
import argparse
import json
from pathlib import Path

from .case import Case
from .evaluator import Evaluator
from .geometry import GeometryBuilder
from .solver import Solver


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", type=Path, default=Path("runs/example"))
    parser.add_argument("--config", type=Path, default=Path("case_config.json"))
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    case = Case.from_config(args.case, config)

    GeometryBuilder().build(case)
    Solver().run(case)
    metrics = Evaluator().run(case)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
