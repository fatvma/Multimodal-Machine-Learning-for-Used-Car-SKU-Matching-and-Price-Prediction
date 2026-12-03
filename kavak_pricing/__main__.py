"""Command line entry point.

    python -m kavak_pricing predict  --data-dir data/ --out predictions.csv [--overrides f.csv]
                                     [--as-of YYYY-MM-DD] [--seed 0] [--cache-dir .cache]
    python -m kavak_pricing validate --data-dir data/ [--out-dir artifacts/validation] [--mlflow]
"""
from __future__ import annotations

import argparse
import os
import sys
import warnings

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
warnings.filterwarnings("ignore", category=UserWarning)

from .data import DataError  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="kavak_pricing", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("predict", help="train on the labelled data and predict listings_test.csv")
    pp.add_argument("--data-dir", required=True, help="folder laid out like data/")
    pp.add_argument("--out", required=True, help="path of the predictions CSV to write")
    pp.add_argument("--overrides", default=None, help="reviewer overrides CSV (overrides_example.csv format)")
    pp.add_argument("--as-of", default=None, help="YYYY-MM-DD; default = latest listing_date in the data")
    pp.add_argument("--seed", type=int, default=0)
    pp.add_argument("--cache-dir", default=".cache", help="CLIP embedding cache (content-addressed)")

    pv = sub.add_parser("validate", help="run the validation suite (numbers used in the report)")
    pv.add_argument("--data-dir", required=True)
    pv.add_argument("--out-dir", default="artifacts/validation")
    pv.add_argument("--cache-dir", default=".cache")
    pv.add_argument("--seed", type=int, default=0)
    pv.add_argument("--mlflow", action="store_true", help="log params/metrics/artifacts to ./mlruns")
    pv.add_argument("--mlflow-uri", default="mlruns")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "predict":
            from .predict import run_predict
            run_predict(args.data_dir, args.out, args.overrides, args.as_of, args.seed, args.cache_dir)
        else:
            from .run_validation import run_validation
            run_validation(args.data_dir, args.out_dir, args.cache_dir, args.seed, args.mlflow, args.mlflow_uri)
    except DataError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
