#!/usr/bin/env bash
# Re-run every experiment in the paper for one model on one GPU.
#
#   CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce_paper.sh qwen
#   CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce_paper.sh gemma
#   CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce_paper.sh internvl
#   python analysis/paper_tables.py --outputs outputs_rerun
#
# Needs data/xquad and data/thaiocrbench (scripts/prepare_data.py). Every step
# resumes if interrupted.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?usage: reproduce_paper.sh <qwen|gemma|internvl> [out_dir]}
OUT=${2:-outputs_rerun}
case $MODEL in
  qwen|internvl) TOP=35; MID=27 ;;
  gemma)         TOP=47; MID=36 ;;
  *) echo "unknown model: $MODEL"; exit 1 ;;
esac
IV=$OUT/interventions/$MODEL
PY=${PYTHON:-python}

# Table 1: free-form and Oracle on rendered XQuAD (5 languages)
$PY scripts/run_behavior.py --model "$MODEL" --data_dir data/xquad --langs en zh vi th hi \
  --conditions freeform oracle --out_dir "$OUT/behavior/$MODEL"

# Sec. 4: LogitLens at the final input position
$PY scripts/run_logitlens.py --model "$MODEL" --langs th hi --out_dir "$OUT/logitlens/$MODEL"

for LANG in th hi; do
  # Table 2: aligned and shuffled English donors at the final block
  $PY scripts/run_interventions.py run --model "$MODEL" --target_lang "$LANG" \
    --conditions P0 P_last C_shuffle_last --layers "$TOP" --out "$IV/donor_en_to_$LANG.json"

  # Table 3: in-sample steering (direction fitted on the 400 test items)
  $PY scripts/run_interventions.py run --model "$MODEL" --target_lang "$LANG" \
    --conditions P0 S_plus S_minus S_rand --layers "$MID" --steer_alphas 1 \
    --out "$IV/steer_insample_en_to_$LANG.json"

  # Table 3: held-out steering (direction fitted on items 401-700)
  $PY scripts/run_interventions.py fitsteer --model "$MODEL" --target_lang "$LANG" \
    --ids data/ids/xquad_heldout_300.json --layers "$MID" \
    --save_steer_vectors "$IV/steer_heldout_en_to_$LANG.pt"
  $PY scripts/run_interventions.py run --model "$MODEL" --target_lang "$LANG" \
    --conditions P0 S_plus S_minus S_rand --layers "$MID" --steer_alphas 1 \
    --load_steer_vectors "$IV/steer_heldout_en_to_$LANG.pt" --out "$IV/steer_heldout_en_to_$LANG.json"
done

# Sec. 5.4: ThaiOCRBench (real Thai images)
$PY scripts/run_behavior.py --model "$MODEL" --data_dir data/thaiocrbench --langs th --ids all \
  --conditions freeform --out_dir "$OUT/behavior_thaiocrbench/$MODEL"
$PY scripts/run_interventions.py run --model "$MODEL" --target_lang th --no_pairing \
  --data_dir data/thaiocrbench --ids all --conditions P0 S_plus S_minus S_rand --layers "$MID" \
  --steer_alphas 1 --load_steer_vectors "$IV/steer_heldout_en_to_th.pt" \
  --out "$IV/steer_thaiocrbench_th.json"

echo "[DONE] $MODEL -> $OUT"
