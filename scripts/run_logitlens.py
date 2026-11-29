#!/usr/bin/env python
"""LogitLens at the final input position (paper Sec. 4).

For every item, run the prefill on (passage image, question), take the hidden
state at the last input position from `hidden_states[L]` (L = 0 is the
embedding output) for L in {0, N/4, N/2, 3N/4, N-1}, apply the final norm and
the unembedding, and store the top-10 token ids. Scoring against the gold
answer's first token, with a permutation control, is done in
analysis/logitlens.py.

Example:
  python scripts/run_logitlens.py --model qwen --langs th hi --out_dir outputs/logitlens/qwen
"""
import argparse
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcc.config import TEST_IDS  # noqa: E402
from dcc.data import load_ids, load_samples, save_json  # noqa: E402
from dcc.model import VLM  # noqa: E402

TOP_K = 10


def depth_layers(n):
    """[0, N/4, N/2, 3N/4, N-1] as hidden_states indices."""
    layers = sorted({min(int(round(p * n)), n - 1) for p in (0.25, 0.5, 0.75, 1.0)})
    return [0] + layers


@torch.no_grad()
def run(vlm, samples, lang):
    head, norm = vlm.lm_head_and_norm()
    layers = depth_layers(vlm.num_layers)
    results = []
    for i, s in enumerate(samples):
        image = Image.open(s["image_path"]).convert("RGB")
        out = vlm.model(**vlm.build_inputs(image, s["question"], lang),
                        output_hidden_states=True, return_dict=True)
        top = {}
        for L in layers:
            h = norm(out.hidden_states[L][0, -1])
            ids = torch.topk(head(h.unsqueeze(0))[0], k=TOP_K).indices.tolist()
            top[f"layer_{L}"] = {"top_ids": ids,
                                 "top_tokens": [vlm.tokenizer.decode([t]) for t in ids]}
        results.append({"sample_id": s["sample_id"], "answer": s["answer"],
                        "layer_top_tokens": top})
        del out
        torch.cuda.empty_cache()
        if (i + 1) % 50 == 0:
            print(f"[LOGITLENS] {lang} {i + 1}/{len(samples)}")
    return layers, results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data_dir", default="data/xquad")
    ap.add_argument("--langs", nargs="+", default=["th", "hi"])
    ap.add_argument("--ids", default=str(TEST_IDS))
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    vlm = VLM(args.model)
    ids = load_ids(args.ids)
    for lang in args.langs:
        layers, results = run(vlm, load_samples(args.data_dir, lang, ids), lang)
        save_json({"model": vlm.model_name, "language": lang, "layers": layers,
                   "top_k": TOP_K, "n_samples": len(results), "per_sample": results},
                  Path(args.out_dir) / f"logitlens_{lang}.json")


if __name__ == "__main__":
    main()
