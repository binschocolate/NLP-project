#!/usr/bin/env bash
#SBATCH --job-name=lens-qwen25
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%j.out
# Qwen2.5-VL-7B logit lens + residual 캐싱 (pilot 220358 문항 기준)
# 제출 (master, hyposcene 루트에서):
#   sbatch scripts/mi/logit_lens_qwen25.sbatch smoke   # 고유 입력 30개만
#   sbatch scripts/mi/logit_lens_qwen25.sbatch full    # 전체 (O/V/H/R 3,600문항, 고유 입력 2,520개)
# 결과: /data/$USER/results/hyposcene/job-<jobid>/
set -euo pipefail
MODE="${1:-smoke}"
case "$MODE" in smoke) LIMIT=30 ;; full) LIMIT=0 ;; *) echo "smoke 또는 full"; exit 2 ;; esac

REPO=/data/$USER/repos/hyposcene
PILOT=$REPO/results/pilot-220358
MODEL_SOURCE=/data/$USER/models/Qwen2.5-VL-7B-Instruct
RUN_ID=qwen25-new-pilot-6cc66aa15c
EVAL_ID=ev-898dfc6b0f
DEST=/data/$USER/results/hyposcene/job-${SLURM_JOB_ID}
LOCAL_BASE=/local_datasets/$USER

source /data/$USER/anaconda3/etc/profile.d/conda.sh && conda activate hyposcene
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import torch
assert torch.cuda.get_device_properties(0).total_memory >= 23 * 1024**3, "24GB급 GPU 필요 (7B bf16). --nodelist로 RTX 3090 노드 지정"
PY
test -f "$MODEL_SOURCE/config.json"
test -d "$PILOT/artifacts/behavior/runs/$RUN_ID"
mkdir -p "$LOCAL_BASE"

# 디스크 확인: 모델 + hidden(~5GB) + 여유 5GB
MODEL_BYTES=$(du -sb "$MODEL_SOURCE" | awk '{print $1}')
FREE_BYTES=$(df -B1 --output=avail "$LOCAL_BASE" | tail -1 | tr -d ' ')
NEEDED_BYTES=$((MODEL_BYTES + 10 * 1024 * 1024 * 1024))
echo "Local available: $FREE_BYTES / required: $NEEDED_BYTES"
if (( FREE_BYTES < NEEDED_BYTES )); then
  echo "로컬 디스크 부족. 다른 노드로 제출: sbatch --nodelist=<노드> ..."; exit 3
fi

WORK=$(mktemp -d "$LOCAL_BASE/lens-${SLURM_JOB_ID}-XXXXXX")
finish() {
  status=$?
  trap - EXIT
  mkdir -p "$DEST"
  if [ -d "$WORK/out" ] && cp -r "$WORK/out/." "$DEST/"; then
    cp "$0" "$DEST/" 2>/dev/null || true
    echo "$status" > "$DEST/job_exit_code.txt"
    echo "결과: $DEST"
    rm -rf -- "$WORK"
  else
    echo "결과 복사 실패. 로컬 보존: $WORK"; status=4
  fi
  exit "$status"
}
trap finish EXIT

export TMPDIR="$WORK/tmp" HF_HOME="$WORK/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$WORK/pilot/artifacts/behavior/runs" "$WORK/pilot/artifacts/behavior/manifests" "$WORK/pilot/artifacts/datasets"

echo "[copy] model / pilot artifacts → $WORK"
cp -a "$MODEL_SOURCE" "$WORK/model"
cp -a "$PILOT/artifacts/behavior/runs/$RUN_ID" "$WORK/pilot/artifacts/behavior/runs/"
cp -a "$PILOT/artifacts/behavior/manifests/." "$WORK/pilot/artifacts/behavior/manifests/"
cp -a "$PILOT/artifacts/datasets/." "$WORK/pilot/artifacts/datasets/"

ARGS=(--model-path "$WORK/model" --pilot-dir "$WORK/pilot" --run-id "$RUN_ID" --eval-id "$EVAL_ID"
      --out-dir "$WORK/out" --save-hidden)
if (( LIMIT > 0 )); then ARGS+=(--limit "$LIMIT"); fi
python "$REPO/scripts/mi/logit_lens.py" "${ARGS[@]}"
