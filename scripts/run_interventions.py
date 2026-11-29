#!/usr/bin/env python
"""Final-position interventions (paper Sec. 5, Tables 2-3).

Conditions (all act on the last input position during the target prefill;
generated tokens are never patched):

  P0              unpatched baseline
  P_last          replace the output of block L with the ALIGNED English
                  donor's state (same XQuAD item)
  C_shuffle_last  same, but the donor state comes from a DIFFERENT English
                  item (fixed derangement, seed 42)
  S_plus          add  alpha * v_L   (v_L = mean EN state - mean target state)
  S_minus         add -alpha * v_L
  S_rand          add  alpha * r_L   (seeded random direction, ||r_L|| = ||v_L||)

Steering conditions are expanded per alpha, e.g. S_plus_a1. Every prediction
is scored against the target-language gold (`anls`) and against the aligned
English gold (`anls_donor_gold`); shuffled-donor predictions are also scored
against the shuffled donor's English gold (`anls_shuffled_donor_gold`).

Modes
  fitsteer  compute v_L / r_L on a set of aligned pairs and save them (.pt)
  run       generate under the requested conditions; steering uses vectors
            fitted on the same pairs, or loaded with --load_steer_vectors

Examples (Qwen3-VL-8B, Thai):
  # Table 2: aligned and shuffled donors at the final block
  python scripts/run_interventions.py run --model qwen --target_lang th \
      --conditions P0 P_last C_shuffle_last --layers 35 \
      --out outputs/interventions/qwen/donor_en_to_th.json
  # Table 3: held-out direction (fit on items 401-700, apply to the 400 test items)
  python scripts/run_interventions.py fitsteer --model qwen --target_lang th \
      --ids data/ids/xquad_heldout_300.json --layers 27 \
      --save_steer_vectors outputs/interventions/qwen/steer_heldout_en_to_th.pt
  python scripts/run_interventions.py run --model qwen --target_lang th \
      --conditions P0 S_plus S_minus S_rand --layers 27 --steer_alphas 1 \
      --load_steer_vectors outputs/interventions/qwen/steer_heldout_en_to_th.pt \
      --out outputs/interventions/qwen/steer_heldout_en_to_th.json
  # Real images (no English twin): apply the XQuAD direction to ThaiOCRBench
  python scripts/run_interventions.py run --model qwen --target_lang th --no_pairing \
      --data_dir data/thaiocrbench --ids all --conditions P0 S_plus S_minus S_rand \
      --layers 27 --load_steer_vectors outputs/interventions/qwen/steer_heldout_en_to_th.pt \
      --out outputs/interventions/qwen/steer_thaiocrbench_th.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcc.config import MAX_NEW_TOKENS_INTERVENTION, SEED, TEST_IDS  # noqa: E402
from dcc.data import load_ids, load_samples, save_json  # noqa: E402
from dcc.metrics import compute_anls  # noqa: E402
from dcc.model import VLM  # noqa: E402

DONOR_CONDITIONS = ("P_last", "C_shuffle_last")
STEER_CONDITIONS = ("S_plus", "S_minus", "S_rand")
ALL_CONDITIONS = ("P0",) + DONOR_CONDITIONS + STEER_CONDITIONS


# ----------------------------------------------------------------------------
# Pairs and the shuffled-donor derangement
# ----------------------------------------------------------------------------
def make_pairs(donor_samples, target_samples):
    """Aligned (donor, target) pairs sorted by item id."""
    donor = {s["sample_id"]: s for s in donor_samples}
    target = {s["sample_id"]: s for s in target_samples}
    return [(donor[i], target[i]) for i in sorted(set(donor) & set(target))]


def derangement(n, seed=SEED):
    """Seeded permutation of range(n) without fixed points."""
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    for i, j in enumerate(perm):
        if j == i and i + 1 < n:
            perm[i], perm[i + 1] = perm[i + 1], perm[i]
    if n > 1 and perm[-1] == n - 1:
        perm[0], perm[-1] = perm[-1], perm[0]
    assert all(j != i for i, j in enumerate(perm))
    return perm


# ----------------------------------------------------------------------------
# Caching the last-position states
# ----------------------------------------------------------------------------
@torch.no_grad()
def last_position_states(vlm, sample, lang, layers):
    """{L: output of block L at the last input position} (bfloat16, CPU).
    hidden_states[L + 1] is the output of block L."""
    image = Image.open(sample["image_path"]).convert("RGB")
    out = vlm.model(**vlm.build_inputs(image, sample["question"], lang),
                    output_hidden_states=True, return_dict=True)
    states = {L: out.hidden_states[L + 1][0, -1].to(torch.bfloat16).cpu() for L in layers}
    del out
    torch.cuda.empty_cache()
    return states


def build_cache(vlm, samples, lang, layers, path):
    """Load or compute the last-position states of `samples`; saved to `path`
    so interrupted runs can resume."""
    cache = torch.load(path) if path.exists() else {}
    todo = [s for s in samples
            if s["sample_id"] not in cache or not set(layers) <= set(cache[s["sample_id"]])]
    for i, s in enumerate(todo):
        states = last_position_states(vlm, s, lang, layers)
        cache[s["sample_id"]] = {**cache.get(s["sample_id"], {}), **states}
        if (i + 1) % 50 == 0 or i + 1 == len(todo):
            print(f"[CACHE] {lang}: {i + 1}/{len(todo)}")
            torch.save(cache, path)
    return cache


# ----------------------------------------------------------------------------
# Steering directions
# ----------------------------------------------------------------------------
def fit_steering(donor_cache, target_cache, pairs, layers, seed=SEED):
    """v_L = mean donor state - mean target state at the last position, and a
    random direction r_L with the same norm. Layers are processed in sorted
    order with one torch generator, so r_L is deterministic given `layers`."""
    gen = torch.Generator().manual_seed(seed)
    vecs, rands, stats = {}, {}, {}
    for L in sorted(layers):
        d = torch.stack([donor_cache[dn["sample_id"]][L].float() for dn, _ in pairs])
        t = torch.stack([target_cache[tg["sample_id"]][L].float() for _, tg in pairs])
        v = d.mean(0) - t.mean(0)
        r = torch.randn(v.shape, generator=gen)
        r = r / r.norm() * v.norm()
        vecs[L], rands[L] = v, r
        stats[L] = {"n": len(pairs), "norm_v": v.norm().item(),
                    "mean_norm_target_last": t.norm(dim=1).mean().item()}
        print(f"[STEER] L{L}: n={len(pairs)} ||v||={stats[L]['norm_v']:.2f}")
    return vecs, rands, stats


def load_steering(path, layers):
    d = torch.load(path, weights_only=False)
    missing = [L for L in layers if L not in d["vectors"]]
    if missing:
        raise ValueError(f"{path} has no direction for layers {missing}")
    return ({L: d["vectors"][L] for L in layers}, {L: d["random"][L] for L in layers},
            {L: d["stats"].get(L, {}) for L in layers})


# ----------------------------------------------------------------------------
# Generation with a hook on one decoder block
# ----------------------------------------------------------------------------
def parse_condition(name):
    """'S_plus_a1' -> ('S_plus', 1.0); 'P_last' -> ('P_last', None)."""
    for base in STEER_CONDITIONS:
        if name.startswith(base + "_a"):
            return base, float(name[len(base) + 2:])
    return name, None


@torch.no_grad()
def generate_intervened(vlm, inputs, layer, donor_state=None, steer=None, max_new_tokens=24):
    """Generate with the last-position output of block `layer` replaced by
    `donor_state` or shifted by `steer` during the prefill only."""
    if donor_state is None and steer is None:
        return vlm.generate_from_inputs(inputs, max_new_tokens)
    block = vlm.transformer_blocks()[layer]
    param = next(block.parameters())
    prefill_len = inputs["input_ids"].shape[1]
    donor = None if donor_state is None else donor_state.to(param.device, param.dtype)
    shift = None if steer is None else steer.to(param.device, torch.float32)

    def hook(_module, _inp, output):
        hidden = output[0] if isinstance(output, tuple) else output
        if hidden.shape[1] != prefill_len:      # decoding step: leave untouched
            return output
        hidden = hidden.clone()
        if donor is not None:
            hidden[0, -1] = donor
        else:
            hidden[0, -1] = (hidden[0, -1].float() + shift).to(hidden.dtype)
        return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden

    handle = block.register_forward_hook(hook)
    try:
        return vlm.generate_from_inputs(inputs, max_new_tokens)
    finally:
        handle.remove()


def combos(conditions, layers, alphas):
    out = []
    for c in conditions:
        if c == "P0":
            out.append(("P0", None))
        elif c in STEER_CONDITIONS:
            out += [(f"{c}_a{a:g}", L) for a in alphas for L in layers]
        else:
            out += [(c, L) for L in layers]
    return out


def combo_key(name, layer):
    return name if layer is None else f"{name}_L{layer}"


def run_conditions(vlm, pairs, args, donor_cache, vecs, rands):
    todo = combos(args.conditions, args.layers, args.steer_alphas)
    perm = derangement(len(pairs))
    partial = Path(str(args.out) + ".partial.jsonl")
    done = {}
    if partial.exists():
        for line in partial.open(encoding="utf-8"):
            rec = json.loads(line)
            done[(rec["sample_id"], rec["combo_key"])] = rec
        print(f"[RUN] resuming: {len(done)} predictions already saved")

    results = {}
    with partial.open("a", encoding="utf-8") as fout:
        for idx, (donor_s, target_s) in enumerate(pairs):
            shuffled_s = pairs[perm[idx]][0]
            inputs = None
            for name, L in todo:
                key = combo_key(name, L)
                if (target_s["sample_id"], key) in done:
                    results.setdefault(key, []).append(done[(target_s["sample_id"], key)])
                    continue
                if inputs is None:
                    image = Image.open(target_s["image_path"]).convert("RGB")
                    inputs = vlm.build_inputs(image, target_s["question"], args.target_lang)
                base, alpha = parse_condition(name)
                donor_state = steer = None
                if base == "P_last":
                    donor_state = donor_cache[donor_s["sample_id"]][L]
                elif base == "C_shuffle_last":
                    donor_state = donor_cache[shuffled_s["sample_id"]][L]
                elif base in STEER_CONDITIONS:
                    direction = rands[L] if base == "S_rand" else vecs[L]
                    steer = (-alpha if base == "S_minus" else alpha) * direction.float()
                pred = generate_intervened(vlm, inputs, L if L is not None else 0,
                                           donor_state, steer, args.max_new_tokens)
                rec = {"sample_id": target_s["sample_id"], "combo_key": key, "condition": name,
                       "layer": L, "answer": target_s["answer"], "prediction": pred,
                       "anls": compute_anls(pred, target_s["answer"])}
                if not args.no_pairing:
                    rec.update({"donor_gold": donor_s["answer"],
                                "anls_donor_gold": compute_anls(pred, donor_s["answer"])})
                    if base == "C_shuffle_last":
                        rec.update({"donor_sample_id": shuffled_s["sample_id"],
                                    "shuffled_donor_gold": shuffled_s["answer"],
                                    "anls_shuffled_donor_gold": compute_anls(pred, shuffled_s["answer"])})
                results.setdefault(key, []).append(rec)
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            if (idx + 1) % 25 == 0:
                print(f"[RUN] {idx + 1}/{len(pairs)} items")
    return results


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["run", "fitsteer"])
    ap.add_argument("--model", required=True, help="qwen | gemma | internvl | HF model id")
    ap.add_argument("--data_dir", default="data/xquad")
    ap.add_argument("--donor_lang", default="en")
    ap.add_argument("--target_lang", required=True)
    ap.add_argument("--ids", default=str(TEST_IDS),
                    help="JSON list of item ids, or 'all' for every item in data_dir")
    ap.add_argument("--layers", type=int, nargs="+", required=True,
                    help="decoder block index(es); paper: top = 35/47/35, mid = 27/36/27")
    ap.add_argument("--conditions", nargs="+", default=["P0", "P_last", "C_shuffle_last"],
                    choices=ALL_CONDITIONS)
    ap.add_argument("--steer_alphas", type=float, nargs="+", default=[1.0])
    ap.add_argument("--load_steer_vectors", default=None,
                    help="apply directions fitted elsewhere (held-out items or another dataset)")
    ap.add_argument("--save_steer_vectors", default=None, help="(fitsteer) output .pt path")
    ap.add_argument("--no_pairing", action="store_true",
                    help="target-only data without an English twin (P0 and S_* with loaded vectors)")
    ap.add_argument("--max_new_tokens", type=int, default=MAX_NEW_TOKENS_INTERVENTION)
    ap.add_argument("--out", default=None, help="(run) output JSON path")
    args = ap.parse_args()

    if args.mode == "run" and not args.out:
        ap.error("run mode needs --out")
    if args.mode == "fitsteer" and not args.save_steer_vectors:
        ap.error("fitsteer mode needs --save_steer_vectors")
    ids = None if args.ids == "all" else load_ids(args.ids)
    targets = load_samples(args.data_dir, args.target_lang, ids)
    if args.no_pairing:
        bad = [c for c in args.conditions if c in DONOR_CONDITIONS]
        if bad or (args.mode == "run" and not args.load_steer_vectors
                   and any(c in STEER_CONDITIONS for c in args.conditions)):
            ap.error("--no_pairing supports P0 and S_* with --load_steer_vectors only")
        pairs = [(t, t) for t in targets]
    else:
        pairs = make_pairs(load_samples(args.data_dir, args.donor_lang, ids), targets)
    print(f"[RUN] {len(pairs)} items, layers {args.layers}")

    vlm = VLM(args.model)
    out_path = Path(args.save_steer_vectors if args.mode == "fitsteer" else args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = out_path.parent / "cache"
    cache_dir.mkdir(exist_ok=True)
    tag = f"{vlm.family}_{Path(args.data_dir).name}"

    steer_conds = any(c in STEER_CONDITIONS for c in args.conditions)
    fit_here = args.mode == "fitsteer" or (steer_conds and not args.load_steer_vectors)
    need_donor = not args.no_pairing and (fit_here or any(c in DONOR_CONDITIONS for c in args.conditions))

    donor_cache = target_cache = None
    if need_donor:
        donor_cache = build_cache(vlm, [d for d, _ in pairs], args.donor_lang, args.layers,
                                  cache_dir / f"{tag}_{args.donor_lang}.pt")
    if fit_here:
        target_cache = build_cache(vlm, [t for _, t in pairs], args.target_lang, args.layers,
                                   cache_dir / f"{tag}_{args.target_lang}.pt")

    vecs = rands = stats = {}
    if fit_here:
        vecs, rands, stats = fit_steering(donor_cache, target_cache, pairs, args.layers)
    elif steer_conds:
        vecs, rands, stats = load_steering(args.load_steer_vectors, args.layers)

    if args.mode == "fitsteer":
        torch.save({"vectors": vecs, "random": rands, "stats": stats,
                    "meta": {"model": vlm.model_name, "donor_lang": args.donor_lang,
                             "target_lang": args.target_lang, "layers": args.layers,
                             "n_fit": len(pairs), "ids": args.ids}}, out_path)
        print(f"[DONE] steering directions -> {out_path}")
        return

    results = run_conditions(vlm, pairs, args, donor_cache, vecs, rands)
    save_json({
        "model": vlm.model_name, "model_family": vlm.family, "num_layers": vlm.num_layers,
        "data_dir": str(args.data_dir), "donor_lang": args.donor_lang,
        "target_lang": args.target_lang, "n_items": len(pairs), "conditions": args.conditions,
        "layers": args.layers, "steer_alphas": args.steer_alphas,
        "steer_vectors_from": args.load_steer_vectors, "no_pairing": args.no_pairing,
        "max_new_tokens": args.max_new_tokens,
        "steering": {str(L): s for L, s in stats.items()},
        "results": {k: {"n_samples": len(v), "mean_anls": float(np.mean([r["anls"] for r in v])),
                        "per_sample": v} for k, v in results.items()},
    }, out_path)
    print(f"[DONE] {out_path}")


if __name__ == "__main__":
    main()
