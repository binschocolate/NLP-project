#!/usr/bin/env bash
#SBATCH --job-name=probe-qwen25
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%j.out
# Qwen2.5-VL-7B linear probing (logit lens job 220464의 hidden 캐시 사용)
# 제출 (master, hyposcene 루트에서): sbatch scripts/mi/probe_qwen25.sbatch [lens job 번호, 기본 220464]
# 결과: /data/$USER/results/hyposcene/job-<이 작업 번호>/probe.csv
set -euo pipefail
LENS_JOB="${1:-220464}"
REPO=/data/$USER/repos/hyposcene
LENS=/data/$USER/results/hyposcene/job-$LENS_JOB
SCENES=$REPO/results/pilot-220358/artifacts/datasets/ds-01fb8313c79a/scenes.jsonl
DEST=/data/$USER/results/hyposcene/job-${SLURM_JOB_ID}
LOCAL_BASE=/local_datasets/$USER

source /data/$USER/anaconda3/etc/profile.d/conda.sh && conda activate hyposcene
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import torch
assert torch.cuda.get_device_properties(0).total_memory >= 23 * 1024**3, "24GB급 GPU 필요 (7B bf16). --nodelist로 RTX 3090 노드 지정"
PY
for f in hidden.npy hidden_mask.npy meta.json items.jsonl inputs.jsonl; do test -f "$LENS/$f"; done
test -f "$SCENES"

mkdir -p "$LOCAL_BASE"
NEED=$(( $(du -sb "$LENS/hidden.npy" | awk '{print $1}') + 3 * 1024 * 1024 * 1024 ))
FREE=$(df -B1 --output=avail "$LOCAL_BASE" | tail -1 | tr -d ' ')
echo "Local available: $FREE / required: $NEED"
if (( FREE < NEED )); then echo "로컬 디스크 부족. --nodelist로 다른 노드 지정"; exit 3; fi

WORK=$(mktemp -d "$LOCAL_BASE/probe-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$WORK"' EXIT
mkdir -p "$WORK/lens" "$DEST"
echo "[copy] hidden cache → $WORK/lens"
cp "$LENS"/{hidden.npy,hidden_mask.npy,meta.json,items.jsonl,inputs.jsonl} "$WORK/lens/"

export PYTHONUNBUFFERED=1
python "$REPO/scripts/mi/probe_hidden.py" --lens-dir "$WORK/lens" --scenes "$SCENES" \
  --out "$DEST/probe.csv" 2>&1 | tee "$DEST/probe.log"
cp "$0" "$DEST/" 2>/dev/null || true
echo "결과: $DEST"
