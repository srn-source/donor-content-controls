#!/usr/bin/env python
"""Recompute every number in the paper's tables from the per-item outputs.

  python analysis/paper_tables.py                     # all sections
  python analysis/paper_tables.py --only table2 table3
  python analysis/paper_tables.py --outputs my_outputs --single_baseline

Sections: table1 (behavior), logitlens, table2 (donor patching),
table3 (steering), real (ThaiOCRBench). Needs no GPU. The logitlens section
loads the three tokenizers from the Hugging Face Hub (Gemma requires accepting
its license).

Baseline failures. Recovery is measured on items the unpatched model gets
wrong (target-gold ANLS = 0 under P0). The paper's numbers come from several
runs, and each column uses the baseline below (`--single_baseline` instead
uses the P0 of the same file for everything):
  * EN-gold recovery, P and C rows of Table 2, and the in-sample Latin /
    EN-gold columns of Table 3: P0 of the original aligned sweep
    (`aligned_sweep_en_to_<lang>.json`).
  * Exact, donor match, and target recovery of the C rows: P0 of the
    shuffled-donor run (`donor_en_to_<lang>.json`).
  * Steering excess: P0 of the held-out steering run.
If you re-run the experiments with this repository, each model/language has a
single run, so all baselines coincide.
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dcc.config import LANGS, LAYERS, MODEL_ALIASES, MODEL_NAMES, TARGET_LANGS  # noqa: E402
from dcc.metrics import (bootstrap_ci, compute_anls, exact_match, exact_norm,  # noqa: E402
                         is_wrong_script, script_fraction)

FAMS = ["qwen", "gemma", "internvl"]


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def by_id(records):
    return {r["sample_id"]: r for r in records}


def ci_str(m, lo, hi, signed=False):
    f = (lambda x: f"{x:+.3f}") if signed else (lambda x: f"{x:.3f}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


class Run:
    """One intervention output file."""

    def __init__(self, path):
        self.path = Path(path)
        self.d = load(path)
        self.res = self.d["results"]

    def cond(self, key):
        return by_id(self.res[key]["per_sample"])

    def failures(self):
        return [i for i, r in self.cond("P0").items() if r["anls"] == 0]


# ----------------------------------------------------------------------------
def table1(out):
    print("\n## Table 1: rendered XQuAD, 400 items per language (ANLS, 95% bootstrap CI)\n")
    print("| Model | Condition | " + " | ".join(l.upper() for l in LANGS) + " |")
    print("|---|---|" + "---|" * len(LANGS))
    for fam in FAMS:
        rows = {"Free-form": [], "Oracle": [], "Wrong script (%)": []}
        for lang in LANGS:
            for cond, label in [("freeform", "Free-form"), ("oracle", "Oracle")]:
                recs = load(out / f"behavior/{fam}/{cond}_{lang}.json")["per_sample"]
                m, lo, hi = bootstrap_ci([r["anls"] for r in recs])
                rows[label].append(f"{m:.3f} [{lo:.2f}, {hi:.2f}]")
            recs = load(out / f"behavior/{fam}/freeform_{lang}.json")["per_sample"]
            fails = [r for r in recs if r["anls"] == 0]
            wrong = sum(is_wrong_script(r["prediction"], r["answer"], lang) for r in fails)
            rows["Wrong script (%)"].append(f"{100 * wrong / len(fails):.1f}")
        for label, cells in rows.items():
            print(f"| {MODEL_NAMES[fam]} | {label} | " + " | ".join(cells) + " |")


# ----------------------------------------------------------------------------
def logitlens(out):
    """First-token LogitLens hit rate on free-form failures, with a
    permutation control that scores another item's gold."""
    from transformers import AutoTokenizer

    def first_ids(tok, text):
        text = (text or "").strip()
        ids = set()
        for variant in (text, f" {text}"):
            enc = tok.encode(variant, add_special_tokens=False) if text else []
            if enc:
                ids.add(enc[0])
        return ids

    def derange(items):
        rng = random.Random(42)
        shuffled = items[:]
        for _ in range(200):
            rng.shuffle(shuffled)
            if all(a != b for a, b in zip(items, shuffled)):
                break
        return shuffled

    print("\n## LogitLens: final input position, top-10 first-token hit on free-form failures\n")
    print("| Model | Lang | Failures | Hit (final layer) | Permutation control |")
    print("|---|---|---|---|---|")
    for fam in FAMS:
        tok = AutoTokenizer.from_pretrained(MODEL_ALIASES[fam], trust_remote_code=True)
        for lang in TARGET_LANGS:
            d = load(out / f"logitlens/{fam}/logitlens_{lang}.json")
            anls = {r["sample_id"]: r["anls"] for r in
                    load(out / f"behavior/{fam}/freeform_{lang}.json")["per_sample"]}
            wrong = [r for r in d["per_sample"] if anls.get(r["sample_id"]) == 0]
            gold = [first_ids(tok, r["answer"]) for r in wrong]
            ctrl = derange(gold)
            key = f"layer_{max(d['layers'])}"
            n = hit = hit_c = 0
            for r, g, c in zip(wrong, gold, ctrl):
                if not g:
                    continue
                top = set(r["layer_top_tokens"][key]["top_ids"])
                n += 1
                hit += bool(top & g)
                hit_c += bool(top & c)
            print(f"| {MODEL_NAMES[fam]} | {lang.upper()} | {n} | {hit / n:.3f} | {hit_c / n:.3f} |")


# ----------------------------------------------------------------------------
def table2(out, single_baseline=False):
    print("\n## Table 2: final-block patching with aligned (P) and shuffled (C) English donors\n")
    print("| Dir | Model | Patch | Latin | EN-gold rec. [95% CI] | Exact | Donor match (exact) | Target rec. |")
    print("|---|---|---|---|---|---|---|---|")
    for lang in TARGET_LANGS:
        for fam in FAMS:
            top = LAYERS[fam]["top"]
            shuf = Run(out / f"interventions/{fam}/donor_en_to_{lang}.json")
            aligned_path = out / f"interventions/{fam}/aligned_sweep_en_to_{lang}.json"
            aligned = shuf if single_baseline or not aligned_path.exists() else Run(aligned_path)
            fails_a, fails_s = aligned.failures(), shuf.failures()
            en_gold = {i: r["donor_gold"] for i, r in shuf.cond("P0").items()}  # aligned item's EN answer

            for label, run, key, fails in [("P", aligned, f"P_last_L{top}", fails_a),
                                           ("C", shuf, f"C_shuffle_last_L{top}", fails_s)]:
                recs = run.cond(key)
                latin = np.mean([script_fraction(r["prediction"], "latin") for r in recs.values()])
                rec = bootstrap_ci([compute_anls(recs[i]["prediction"], en_gold[i]) > 0 for i in fails_a])
                exact = np.mean([exact_match(recs[i]["prediction"], en_gold[i]) for i in fails])
                target = np.mean([recs[i]["anls"] > 0 for i in fails])
                donor = "--"
                if label == "C":
                    dm = np.mean([recs[i]["anls_shuffled_donor_gold"] > 0 for i in fails])
                    dm_ex = np.mean([
                        exact_norm(recs[i]["prediction"]) not in (exact_norm(recs[i]["answer"]),
                                                                  exact_norm(en_gold[i]))
                        and exact_match(recs[i]["prediction"], recs[i]["shuffled_donor_gold"])
                        for i in fails])
                    donor = f"{dm:.3f} ({dm_ex:.3f})"
                print(f"| EN→{lang.upper()} | {MODEL_NAMES[fam]} | {label} | {latin:.3f} | "
                      f"{ci_str(*rec)} | {exact:.3f} | {donor} | {target:.3f} |")


# ----------------------------------------------------------------------------
def table3(out, single_baseline=False):
    print("\n## Table 3: steering at ~75% depth, alpha = 1\n")
    print("| Model | Lang | Latin S+ | Latin S_rand | EN-gold S+ | EN-gold S_rand | "
          "Excess ANLS [95% CI] | Excess exact [95% CI] | ΔANLS S_rand [95% CI] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for fam in FAMS:
        mid = LAYERS[fam]["mid"]
        sp, sm, sr = (f"{c}_a1_L{mid}" for c in ("S_plus", "S_minus", "S_rand"))
        for lang in TARGET_LANGS:
            ins = Run(out / f"interventions/{fam}/steer_insample_en_to_{lang}.json")
            held = Run(out / f"interventions/{fam}/steer_heldout_en_to_{lang}.json")
            aligned_path = out / f"interventions/{fam}/aligned_sweep_en_to_{lang}.json"
            fails = ins.failures() if single_baseline or not aligned_path.exists() \
                else Run(aligned_path).failures()

            Sp, Sr = ins.cond(sp), ins.cond(sr)
            lat = [np.mean([script_fraction(r["prediction"], "latin") for r in X.values()]) for X in (Sp, Sr)]
            en = [np.mean([compute_anls(X[i]["prediction"], X[i]["donor_gold"]) > 0 for i in fails])
                  for X in (Sp, Sr)]

            Hp, Hr, hf = held.cond(sp), held.cond(sr), held.failures()
            exc = bootstrap_ci([(Hp[i]["anls_donor_gold"] > 0) - (Hr[i]["anls_donor_gold"] > 0) for i in hf])
            exc_ex = bootstrap_ci([exact_match(Hp[i]["prediction"], Hp[i]["donor_gold"])
                                   - exact_match(Hr[i]["prediction"], Hr[i]["donor_gold"]) for i in hf])
            P0 = ins.cond("P0")
            d_rand = bootstrap_ci([Sr[i]["anls"] - P0[i]["anls"] for i in P0])
            print(f"| {MODEL_NAMES[fam]} | {lang.upper()} | {lat[0]:.3f} | {lat[1]:.3f} | {en[0]:.3f} | "
                  f"{en[1]:.3f} | {ci_str(*exc, signed=True)} | {ci_str(*exc_ex, signed=True)} | "
                  f"{ci_str(*d_rand, signed=True)} |")


# ----------------------------------------------------------------------------
def real_images(out):
    print("\n## ThaiOCRBench (634 real Thai images)\n")
    print("| Model | Free-form ANLS | Latin P0 | Latin S+ | Latin S_rand | ANLS P0 | ANLS S+ | ANLS S- |")
    print("|---|---|---|---|---|---|---|---|")
    for fam in FAMS:
        mid = LAYERS[fam]["mid"]
        ff = load(out / f"behavior_thaiocrbench/{fam}/freeform_th.json")["per_sample"]
        run = Run(out / f"interventions/{fam}/steer_thaiocrbench_th.json")
        conds = {c: run.cond(c) for c in ("P0", f"S_plus_a1_L{mid}", f"S_rand_a1_L{mid}", f"S_minus_a1_L{mid}")}
        lat = {c: np.mean([script_fraction(r["prediction"], "latin") for r in v.values()]) for c, v in conds.items()}
        an = {c: np.mean([r["anls"] for r in v.values()]) for c, v in conds.items()}
        k = list(conds)
        print(f"| {MODEL_NAMES[fam]} | {np.mean([r['anls'] for r in ff]):.3f} | {lat[k[0]]:.3f} | "
              f"{lat[k[1]]:.3f} | {lat[k[2]]:.3f} | {an[k[0]]:.3f} | {an[k[1]]:.3f} | {an[k[3]]:.3f} |")


SECTIONS = {"table1": table1, "logitlens": logitlens, "table2": table2, "table3": table3, "real": real_images}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--only", nargs="+", choices=list(SECTIONS), default=list(SECTIONS))
    ap.add_argument("--single_baseline", action="store_true",
                    help="use each file's own P0 for every column (see module docstring)")
    args = ap.parse_args()
    out = Path(args.outputs)
    for name in args.only:
        fn = SECTIONS[name]
        fn(out, args.single_baseline) if name in ("table2", "table3") else fn(out)


if __name__ == "__main__":
    main()
