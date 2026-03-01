from __future__ import annotations

import argparse
import sys
from pathlib import Path

from spinevoxel.inference import load_session
from spinevoxel.predict import predict_volume


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spinevoxel",
        description="SpineVoxel: volumetric spine segmentation",
    )

    sub = p.add_subparsers(dest="command", required=True)

    pred = sub.add_parser("predict", help="Run segmentation on a single volume.")
    pred.add_argument(
        "--in",
        dest="in_path",
        required=True,
        help="Input volume path (.nii/.nii.gz/.mha supported by your IO).",
    )
    pred.add_argument(
        "--out",
        dest="out_path",
        required=True,
        help="Output mask path (same space as input).",
    )
    pred.add_argument(
        "--weights",
        dest="onnx_path",
        required=True,
        help="Path to ONNX model weights (.onnx).",
    )
    pred.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    pred.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress non-error logs.",
    )

    return p


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "predict":
        in_path = Path(args.in_path)
        out_path = Path(args.out_path)
        onnx_path = Path(args.onnx_path)

        if not onnx_path.exists():
            print(f"ERROR: weights not found: {onnx_path}", file=sys.stderr)
            return 2

        try:
            session = load_session(onnx_path)  # load once
            predict_volume(
                in_path=in_path,
                out_path=out_path,
                session=session,
                onnx_path=None,  # explicitly unused since session provided
                seed=args.seed,
            )
        except FileNotFoundError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        except Exception as e:
            print(f"ERROR: inference failed: {e}", file=sys.stderr)
            return 1


        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())