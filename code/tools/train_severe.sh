#!/usr/bin/env bash
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$(dirname "$0")/.."
: "${COSH_DATA:?Set COSH_DATA to the severe_simu directory}"
PYTHON=${COSH_PYTHON:-python}
exec "$PYTHON" -u train.py \
  --name severe_simu_phase25 --dataroot "$COSH_DATA" \
  --dataset_mode SH --label_nc 1 --output_nc 1 \
  --phase_mat_key phase_all --phase_scale_rad 25 \
  --warp_mask_losstype none --lambda_phys 0 \
  --batchSize "${COSH_BATCH:-1}" --gpu_ids "${COSH_GPUS:-0}" \
  --nThreads 2 --print_freq 10 --display_freq 500 \
  --save_latest_freq 100 --save_epoch_freq 1 "$@"
