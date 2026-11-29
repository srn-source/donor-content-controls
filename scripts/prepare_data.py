#!/usr/bin/env python
"""Build the evaluation data.

  xquad         render XQuAD passages for the 400 test + 300 held-out items
                (EN, ZH, VI, TH, HI) -> data/xquad/<lang>.json + images
  thaiocrbench  export the 634 short-answer VQA items of ThaiOCRBench
                -> data/thaiocrbench/th.json + images

Examples:
  python scripts/prepare_data.py xquad
  python scripts/prepare_data.py thaiocrbench
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcc.config import HELDOUT_IDS, LANGS, TEST_IDS  # noqa: E402
from dcc.data import load_ids, prepare_thaiocrbench, prepare_xquad  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", choices=["xquad", "thaiocrbench"])
    ap.add_argument("--out_dir", default=None, help="default: data/<dataset>")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    args = ap.parse_args()

    out_dir = Path(args.out_dir or f"data/{args.dataset}")
    if args.dataset == "xquad":
        ids = load_ids(TEST_IDS) + load_ids(HELDOUT_IDS)
        for lang in args.langs:
            prepare_xquad(lang, out_dir, ids)
    else:
        prepare_thaiocrbench(out_dir)


if __name__ == "__main__":
    main()
