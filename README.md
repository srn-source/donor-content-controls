# Changing the Script Is Not Recovering the Answer

Code, item lists and per-item outputs for **"Changing the Script Is Not Recovering the
Answer: Donor-Content Controls for Multilingual OCR-VQA"** (CV4DC 2026 workshop at ACCV 2026).

[![arXiv](https://img.shields.io/badge/arXiv-2611.39588-b31b1b.svg)](https://arxiv.org/abs/2611.39588)

Surapon Nonesung¹, Pakin Siwathammarat², Natapong Nitarach¹, Warit Sirichotedumrong¹,
Pittawat Taveekitworachai¹, Kunat Pipatanakul¹

¹ Typhoon Team, SCB DataX · ² Vidyasirimedhi Institute of Science and Technology (VISTEC)

Multilingual VLMs answer OCR-VQA questions much worse in Thai and Hindi than in English.
One possible reason is *language commitment*: the model holds the answer but fails to
express it in the target language. Patching an English hidden state into the Thai run
changes the output language, but the English donor can also carry the answer. We separate
three effects with two controls:

| Effect | Measured by |
|---|---|
| **Script change** | Latin fraction of the output |
| **Recipient-answer matching** | Baseline failures whose output now matches the item's English gold |
| **Donor-content dependence** | Aligned vs **shuffled** English donors; mean-difference **steering** vs a **random** direction |

Aligned patching matches the English gold on 15–43% of Thai failures; shuffled donors
keep most of the script change but drop these matches to 4.4–5.3% (none under exact match).

## Repository layout

```
dcc/                    shared code
  config.py             languages, prompts, fonts, models, layer indices
  data.py               XQuAD rendering, ThaiOCRBench export, loading
  model.py              wrapper for Qwen3-VL-8B, Gemma-3-12B, InternVL3.5-8B
  metrics.py            ANLS, exact match, script composition, bootstrap
scripts/
  prepare_data.py       build data/xquad and data/thaiocrbench
  run_behavior.py       free-form and Oracle answering            (Table 1)
  run_logitlens.py      LogitLens at the final input position     (Sec. 4)
  run_interventions.py  patching, shuffled donors, steering       (Tables 2-3, Sec. 5.4)
  reproduce_paper.sh    every GPU experiment for one model
analysis/
  paper_tables.py       recompute all table numbers (CPU only)
data/ids/               the 400 test items and 300 held-out items (XQuAD ids)
fonts/download_fonts.sh rendering fonts (downloaded, not redistributed)
outputs/                per-item predictions behind every number in the paper
```

## Setup

```bash
conda create -n dcc python=3.10 -y && conda activate dcc
pip install -r requirements.txt
bash fonts/download_fonts.sh
python -c "from PIL import features; print(features.check('raqm'))"   # must print True
```

Thai and Devanagari need Pillow's raqm layout engine for correct shaping. Gemma 3 is a
gated model: accept its license on Hugging Face and run `huggingface-cli login`.

## Reproduce the tables from the released outputs (no GPU)

```bash
python analysis/paper_tables.py                 # Table 1, LogitLens, Tables 2-3, ThaiOCRBench
python analysis/paper_tables.py --only table2   # one section
```

Every point estimate matches the paper. Bootstrap CI bounds can differ from the paper by
about ±0.01 because the random draws are taken in a different order. The LogitLens section
downloads the three tokenizers.

## Re-run the experiments

```bash
python scripts/prepare_data.py xquad          # renders 700 items x 5 languages
python scripts/prepare_data.py thaiocrbench   # 634 real Thai images
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce_paper.sh qwen
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce_paper.sh gemma
CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce_paper.sh internvl
python analysis/paper_tables.py --outputs outputs_rerun
```

Each script also runs on its own; see its `--help`. For example, the shuffled-donor control
for one model and language:

```bash
python scripts/run_interventions.py run --model qwen --target_lang th \
    --conditions P0 P_last C_shuffle_last --layers 35 \
    --out outputs_rerun/interventions/qwen/donor_en_to_th.json
```

## Paper ↔ code

| Paper | Script | Output file |
|---|---|---|
| Table 1 (free-form, Oracle, wrong script) | `run_behavior.py` | `behavior/<model>/{freeform,oracle}_<lang>.json` |
| Sec. 4 LogitLens | `run_logitlens.py` | `logitlens/<model>/logitlens_<lang>.json` |
| Table 2, P rows | `run_interventions.py` (`P_last`) | `interventions/<model>/aligned_sweep_en_to_<lang>.json` |
| Table 2, C rows | `run_interventions.py` (`C_shuffle_last`) | `interventions/<model>/donor_en_to_<lang>.json` |
| Table 3, Latin and EN-gold columns | `run_interventions.py` (`S_*`, in-sample) | `interventions/<model>/steer_insample_en_to_<lang>.json` |
| Table 3, excess columns | `run_interventions.py fitsteer` + `run` | `interventions/<model>/steer_heldout_en_to_<lang>.{pt,json}` |
| Sec. 5.4 ThaiOCRBench | `run_behavior.py`, `run_interventions.py --no_pairing` | `behavior_thaiocrbench/<model>/freeform_th.json`, `interventions/<model>/steer_thaiocrbench_th.json` |

Layer indices are decoder blocks: patching uses the final block (35 for Qwen and InternVL,
47 for Gemma), steering uses about 75% depth (27, 27, 36).

## Settings

* **Items.** The first 400 XQuAD items in every language (`data/ids/xquad_test_400.json`);
  items 401–700 (`xquad_heldout_300.json`) are used only to fit held-out steering directions.
* **Inference.** Frozen, zero-shot, greedy, bfloat16. Questions are in the target language and
  end with a translated "Answer directly and concisely without additional explanation."
  Generation is capped at 64 new tokens for Table 1 and 24 for interventions.
* **Rendering.** 900 px wide, 40 px padding, 24 px font, 30 px line height, one font per
  language; Thai and Chinese wrap by character.
* **ANLS.** 1 if the prediction contains the gold, otherwise 1 − normalized edit distance,
  set to 0 below 0.5 (case and spaces ignored). **Exact match** ignores case, whitespace and
  common punctuation.
* **Script composition.** Fraction of an output's non-whitespace characters in a script,
  averaged over outputs. **Wrong script** (Table 1) counts zero-ANLS outputs whose letters are
  mostly not in the target script.

## Notes on reproducibility

* **Several runs feed the paper.** The P rows of Table 2 come from the original patching
  sweep; the C rows come from a later run that also contains P0 and `P_last`. Re-running
  bfloat16 generation gave different predictions for some Qwen and Gemma items, so the two
  runs' baselines differ slightly (InternVL is identical). `analysis/paper_tables.py`
  documents which baseline each column uses; `--single_baseline` recomputes every column
  from one run. When you re-run with this repository, each table has one run and the
  distinction disappears.
* **Fonts.** With `fonts/download_fonts.sh`, EN, ZH, VI and TH renders are pixel-identical to
  the paper's images. The paper's exact Noto Sans Devanagari build is not available online;
  the downloaded version gives the same line breaks with small anti-aliasing differences.
* **Hardware and versions.** With the versions in `requirements.txt` on an H100, this code
  reproduces the predictions of the later runs exactly (shuffled-donor run, steering,
  ThaiOCRBench, and all InternVL runs). The earliest Qwen and Gemma runs (part of Table 1,
  LogitLens, Table 2 P rows) used an older software stack. Re-running them changes a few greedy
  predictions, and the LogitLens top-10 lists differ only in the order of near-tied tokens.

## License

Code: MIT. `outputs/` contains questions and answers from
[XQuAD](https://github.com/google-deepmind/xquad) and
[ThaiOCRBench](https://huggingface.co/datasets/scb10x/ThaiOCRBench), both CC BY-SA 4.0, and
is released under CC BY-SA 4.0.

## Citation

```bibtex
@article{nonesung2026donorcontent,
  title     = {Changing the Script Is Not Recovering the Answer: Donor-Content Controls for Multilingual {OCR-VQA}},
  author    = {Nonesung, Surapon and Siwathammarat, Pakin and Nitarach, Natapong and
               Sirichotedumrong, Warit and Taveekitworachai, Pittawat and Pipatanakul, Kunat},
  journal   = {arXiv preprint arXiv:2611.39588},
  note      = {CV4DC Workshop at the Asian Conference on Computer Vision (ACCV)},
  year      = {2026}
}
```
