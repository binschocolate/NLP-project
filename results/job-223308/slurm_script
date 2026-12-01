#!/usr/bin/env bash
#SBATCH --job-name=rq2-patch
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%j.out
# RQ2 activation patching: H ↔ R (참조 장면 선택이 몇 층·어느 토큰에서 정해지나)
# 제출 (master, hyposcene 루트에서):
#   sbatch scripts/mi/rq2_patching.sbatch qwen25 smoke   # 방향당 2쌍
#   sbatch scripts/mi/rq2_patching.sbatch qwen25 full    # 방향당 200쌍
#   sbatch scripts/mi/rq2_patching.sbatch qwen3 full
# 결과: /data/$USER/results/hyposcene/job-<jobid>/rq2_patching.csv
set -euo pipefail
MODEL="${1:?첫 인자: qwen25 또는 qwen3}"
MODE="${2:-smoke}"
case "$MODE" in smoke) EXTRA=(--n-per-dir 2) ;; full) EXTRA=(--n-per-dir 200) ;; *) echo "smoke 또는 full"; exit 2 ;; esac

REPO=/data/$USER/repos/hyposcene
case "$MODEL" in
  qwen25) PILOT=$REPO/results/pilot-220358; LENS=/data/$USER/results/hyposcene/job-220464; MODEL_SOURCE=/data/$USER/models/Qwen2.5-VL-7B-Instruct ;;
  qwen3)  PILOT=$REPO/results/pilot-148096; LENS=/data/$USER/results/hyposcene/job-220869; MODEL_SOURCE=/data/$USER/models/Qwen3-VL-8B-Instruct ;;
  *) echo "qwen25 또는 qwen3"; exit 2 ;;
esac
DEST=/data/$USER/results/hyposcene/job-${SLURM_JOB_ID}
LOCAL_BASE=/local_datasets/$USER

source /data/$USER/anaconda3/etc/profile.d/conda.sh && conda activate hyposcene
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import torch
assert torch.cuda.get_device_properties(0).total_memory >= 23 * 1024**3, "24GB급 GPU 필요. --exclude로 u 노드 제외"
PY
test -f "$MODEL_SOURCE/config.json"; test -f "$LENS/items.jsonl"; test -f "$LENS/inputs.jsonl"

mkdir -p "$LOCAL_BASE"
# 모델 + 여유 1GB (결과는 수 MB). 모델은 반드시 로컬 복사 — NAS에서 직접 로드하지 않음 (셰라프 규칙)
NEED=$(( $(du -sb "$MODEL_SOURCE" | awk '{print $1}') + 1 * 1024 * 1024 * 1024 ))
FREE=$(df -B1 --output=avail "$LOCAL_BASE" | tail -1 | tr -d ' ')
echo "Local available: $FREE / required: $NEED"
if (( FREE < NEED )); then echo "로컬 디스크 부족. --nodelist/--exclude로 다른 노드 지정"; exit 3; fi

WORK=$(mktemp -d "$LOCAL_BASE/rq2-${SLURM_JOB_ID}-XXXXXX")
mkdir -p "$DEST"
finish() {
  status=$?; trap - EXIT
  if [ -d "$WORK/out" ]; then cp -r "$WORK/out/." "$DEST/"; fi
  cp "$0" "$DEST/" 2>/dev/null || true
  echo "$status" > "$DEST/job_exit_code.txt"
  rm -rf -- "$WORK"; echo "결과: $DEST"; exit "$status"
}
trap finish EXIT
export TMPDIR="$WORK/tmp" HF_HOME="$WORK/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$TMPDIR" "$WORK/lens" "$WORK/pilot/artifacts/behavior/runs" "$WORK/pilot/artifacts/datasets"

echo "[copy] model / lens metadata / dataset → $WORK"
cp -a "$MODEL_SOURCE" "$WORK/model"
cp "$LENS"/{items.jsonl,inputs.jsonl,meta.json} "$WORK/lens/"
cp -a "$PILOT/artifacts/behavior/runs/." "$WORK/pilot/artifacts/behavior/runs/"
cp -a "$PILOT/artifacts/datasets/." "$WORK/pilot/artifacts/datasets/"

cd "$REPO/scripts/mi"
python rq2_patching.py --model-path "$WORK/model" --lens-dir "$WORK/lens" \
  --pilot-dir "$WORK/pilot" --out-dir "$WORK/out" "${EXTRA[@]}"
