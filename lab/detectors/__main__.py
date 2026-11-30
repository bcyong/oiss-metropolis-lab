"""uv run python -m lab.detectors inspect <model>: a model's input and output tensors and labels."""

from __future__ import annotations

import argparse

from .models import SPECS, describe


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lab.detectors", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inspect", help="print a model's input and output tensors (what Netron shows)")
    i.add_argument("model", choices=sorted(SPECS))
    args = p.parse_args(argv)
    try:
        print(describe(SPECS[args.model]))
    except FileNotFoundError as e:
        print(f"error: {e}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
