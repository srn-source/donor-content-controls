#!/usr/bin/env python
"""Behavioral conditions (paper Sec. 3-4, Table 1).

  freeform  passage image + question
  oracle    passage image + gold passage text + question (XQuAD only)

Writes <out_dir>/<condition>_<lang>.json with per-item predictions and ANLS.

Example:
  python scripts/run_behavior.py --model qwen --data_dir data/xquad \
      --langs en zh vi th hi --conditions freeform oracle --out_dir outputs/behavior/qwen
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcc.config import LANGS, TEST_IDS  # noqa: E402
from dcc.data import load_ids, load_samples, save_json  # noqa: E402
from dcc.metrics import compute_anls  # noqa: E402
from dcc.model import VLM  # noqa: E402


def run(vlm, samples, lang, condition):
    results = []
    for i, s in enumerate(samples):
        image = Image.open(s["image_path"]).convert("RGB")
        question = s["question"]
        if condition == "oracle":
            question = vlm.oracle_question(s["context"], question, lang)
        pred = vlm.generate(image, question, lang)
        results.append({"sample_id": s["sample_id"], "answer": s["answer"],
                        "prediction": pred, "anls": compute_anls(pred, s["answer"])})
        if (i + 1) % 100 == 0:
            print(f"[{condition.upper()}] {lang} {i + 1}/{len(samples)} "
                  f"ANLS={np.mean([r['anls'] for r in results]):.3f}")
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="qwen | gemma | internvl | HF model id")
    ap.add_argument("--data_dir", default="data/xquad")
    ap.add_argument("--langs", nargs="+", default=LANGS)
    ap.add_argument("--conditions", nargs="+", default=["freeform", "oracle"],
                    choices=["freeform", "oracle"])
    ap.add_argument("--ids", default=str(TEST_IDS),
                    help="JSON list of item ids; pass 'all' to use every item in the data dir")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    ids = None if args.ids == "all" else load_ids(args.ids)
    vlm = VLM(args.model)
    for lang in args.langs:
        samples = load_samples(args.data_dir, lang, ids)
        for cond in args.conditions:
            results = run(vlm, samples, lang, cond)
            mean = float(np.mean([r["anls"] for r in results]))
            save_json({"model": vlm.model_name, "condition": cond, "language": lang,
                       "n_samples": len(results), "mean_anls": mean, "per_sample": results},
                      Path(args.out_dir) / f"{cond}_{lang}.json")
            print(f"[{cond.upper()}] {lang}: ANLS={mean:.3f} (n={len(results)})")


if __name__ == "__main__":
    main()
