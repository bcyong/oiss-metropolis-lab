"""Model tools.

uv run python -m lab.detectors inspect <model>      a model's input and output tensors and labels
uv run --with onnx python -m lab.detectors portable <model> [--force]
                                                rewrite TensorRT-only layers so ONNX Runtime runs it
"""

from __future__ import annotations

import argparse

from .models import SPECS, describe, find_onnx


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m lab.detectors", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser(
        "inspect", help="print a model's input and output tensors (what Netron shows)"
    )
    i.add_argument("model", choices=sorted(SPECS))
    w = sub.add_parser(
        "portable", help="rewrite a model's TensorRT-only layers into standard ONNX ops"
    )
    w.add_argument("model", choices=sorted(SPECS))
    w.add_argument(
        "--force",
        action="store_true",
        help="rewrite again, replacing an earlier rewrite",
    )
    args = p.parse_args(argv)
    try:
        if args.cmd == "portable":
            from .portable import SUFFIX, make_portable

            src = find_onnx(SPECS[args.model])
            if src.name.endswith(SUFFIX):
                if not args.force:
                    print(f"already rewritten: {src} (add --force to rewrite it again)")
                    return 0
                src = src.with_name(src.name.removesuffix(SUFFIX) + ".onnx")
            print(
                f"Rewriting {src.name} (this loads the whole model, so give it a minute)"
            )
            make_portable(src)
        else:
            print(describe(SPECS[args.model]))
    except (FileNotFoundError, RuntimeError, ValueError) as e:
        print(f"error: {e}")
        return 2
    except ImportError:
        print(
            "error: the rewrite needs the onnx package. Run: uv run --with onnx python -m lab.detectors portable "
            + args.model
        )
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
