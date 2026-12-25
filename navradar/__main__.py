"""Command line: python -m navradar [collect | report | run]"""

from __future__ import annotations

import argparse
from pathlib import Path

from .collect import run as collect
from .report import build

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="navradar", description="Navigation feedback radar and update watch"
    )
    parser.add_argument("step", choices=["collect", "report", "run"], help="run = collect, then report")
    step = parser.parse_args().step
    if step in ("collect", "run"):
        collect(ROOT / "config/sources.yaml", ROOT / "data/reviews.duckdb")
    if step in ("report", "run"):
        data = build(ROOT)
        print(f"{data['scopes']['europa']['reviews']} reviews analysed, dashboard: results/dashboard.html")


if __name__ == "__main__":
    main()
