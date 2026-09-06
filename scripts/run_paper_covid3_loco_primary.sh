#!/usr/bin/env bash
set -euo pipefail

# Train fresh branch predictions for the recovered COVID3 LOCO profile. Fusion
# is deliberately a separate, source-only post-training step performed by
# scripts/reproducibility/fuse_paper_profiles.py.
# Usage:
#   scripts/run_paper_covid3_loco_primary.sh REGISTRY MANIFEST_PLAN OUTPUT_DIR

if [ "$#" -ne 3 ]; then
  echo "Usage: $0 REGISTRY MANIFEST_PLAN OUTPUT_DIR" >&2
  exit 2
fi

REGISTRY="$1"
PLAN="$2"
OUT="$3"
PYTHON_BIN="${PYTHON_BIN:-python}"
TASK="covid3_binary_primary"
CELL_ROOT="$OUT/branches/regulon_cell_branch"
STATE_ROOT="$OUT/branches/raw_hvg512_rowzscore_state_branch"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
mkdir -p "$CELL_ROOT" "$STATE_ROOT"

split_rows() {
  "$PYTHON_BIN" - "$PLAN" "$TASK" <<'PY'
import json
import sys

plan = json.load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]]
for outer in plan["outer"]:
    print(f"{outer['dataset_name']}\t{outer['manifest']}")
    for inner in outer["inner"]:
        print(f"{inner['dataset_name']}\t{inner['manifest']}")
PY
}

complete() {
  local branch="$1" dataset="$2"
  [[ -s "$branch/$dataset/summary.json" && -s "$branch/$dataset/fold_0_predictions.csv" ]]
}

run_branch() {
  local branch_name="$1" branch_root="$2" dataset="$3" manifest="$4"
  shift 4
  if complete "$branch_root" "$dataset"; then
    echo "skip completed $branch_name $dataset"
    return
  fi
  local -a command=("$PYTHON_BIN" -m hit_paper.train --dataset "$dataset" --dataset-registry "$REGISTRY" --external-manifest "$manifest" --cohort-robust-mode --external-max-cells-per-patient 2000 --folds 0 --output-dir "$branch_root" --epochs 35 --batch-size 32 --patience 8 --early-stop-metric balanced_acc "$@")
  echo "start $branch_name $dataset"
  "${command[@]}"
  complete "$branch_root" "$dataset"
  echo "done $branch_name $dataset"
}

while IFS=$'\t' read -r dataset manifest; do
  run_branch regulon_cell_branch "$CELL_ROOT" "$dataset" "$manifest" \
    --pseudobulk-stats mean --train-resample-mode subsample --train-resample-fraction 0.8 --train-resample-k 4 --train-keep-original --test-multicrop-views 1 --celltype-embed-dim 0 --composition-hidden-dim 0 --label-smoothing 0.0 --patient-mixup-alpha 0.4 --patient-mixup-prob 0.5 --feature-backbone regulon --cell-branch-late-fusion --cell-branch-late-fusion-alphas 1.0 --cell-branch-crop-size 192 --cell-branch-train-crops 16 --cell-branch-test-crops 32 --cell-branch-sampling hybrid --cell-branch-hybrid-stratified-frac 0.33 --cell-branch-embed-dim 128 --cell-branch-hidden-dim 256 --cell-branch-attn-heads 8 --cell-branch-pooling mean --cell-branch-mixup-alpha 0.4 --cell-branch-mixup-prob 0.5 --cell-branch-mixup-pairing same_label --cell-branch-early-stop-metric same_as_early_stop --cell-branch-fusion-metric auroc --cell-branch-fusion-tie-break smallest_nonzero --cell-branch-fusion-select val_split --cell-branch-fusion-default-alpha 1.0 --no-cell-branch-fusion-calibration --view-consistency-select manual --view-consistency-weight 0.1 --view-consistency-keep-prob 0.8 --state-feature-mode pc1_dualstats_topmean --state-top-genes 64 --state-high-quantile 0.70 --state-source expr --gene-state-mode none --cohort-adversarial-weight 0.005
  run_branch raw_hvg512_rowzscore_state_branch "$STATE_ROOT" "$dataset" "$manifest" \
    --feature-backbone raw_hvg --raw-hvg-top-genes 512 --raw-hvg-normalization row_zscore --gene-state-mode shared_prototype --shared-prototype-k 24 --shared-prototype-top-features 160 --shared-prototype-pca-dim 16 --shared-prototype-token-mode prototype_only --state-feature-mode pc1_dualstats_topmean --state-top-genes 64 --state-high-quantile 0.70 --state-source expr --view-consistency-select manual --view-consistency-weight 0.0 --view-consistency-keep-prob 1.0 --cohort-adversarial-weight 0.020 --hidden-dim 256 --embed-dim 128 --token-self-attn-heads 2
done < <(split_rows)
