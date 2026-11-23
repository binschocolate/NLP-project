#!/usr/bin/env bash
#SBATCH --job-name=ko-qwen3
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm-%j.out
# Qwen3-VL-8B attention knockout (RQ1: 답 색을 이미지 src 영역에서 읽나 vs 가정 문장 쪽에서 읽나)
# 제출 (master, hyposcene 루트에서):
#   sbatch scripts/mi/knockout_qwen3.sbatch smoke <lens작업번호>  # 6문항
#   sbatch scripts/mi/knockout_qwen3.sbatch full <lens작업번호>   # 그룹당 60문항 (H 4그룹 + V + R = 360)
# 결과: /data/$USER/results/hyposcene/job-<jobid>/knockout.csv
set -euo pipefail
MODE="${1:-smoke}"
case "$MODE" in smoke) EXTRA=(--per-group 1) ;; full) EXTRA=(--per-group 60) ;; *) echo "smoke 또는 full"; exit 2 ;; esac

REPO=/data/$USER/repos/hyposcene
PILOT=$REPO/results/pilot-148096
LENS_JOB="${2:?두 번째 인자로 Qwen3 logit lens 작업 번호 필요}"
LENS=/data/$USER/results/hyposcene/job-$LENS_JOB
MODEL_SOURCE=/data/$USER/models/Qwen3-VL-8B-Instruct
DEST=/data/$USER/results/hyposcene/job-${SLURM_JOB_ID}
LOCAL_BASE=/local_datasets/$USER

source /data/$USER/anaconda3/etc/profile.d/conda.sh && conda activate hyposcene
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import torch
assert torch.cuda.get_device_properties(0).total_memory >= 23 * 1024**3, "24GB급 GPU 필요 (8B bf16). --nodelist로 RTX 3090 노드 지정"
PY
test -f "$MODEL_SOURCE/config.json"; test -f "$LENS/items.jsonl"; test -f "$LENS/inputs.jsonl"

mkdir -p "$LOCAL_BASE"
# 모델 + 여유 1GB (결과는 수 MB). 모델은 반드시 로컬 복사 — NAS에서 직접 로드하지 않음 (셰라프 규칙)
NEED=$(( $(du -sb "$MODEL_SOURCE" | awk '{print $1}') + 1 * 1024 * 1024 * 1024 ))
FREE=$(df -B1 --output=avail "$LOCAL_BASE" | tail -1 | tr -d ' ')
echo "Local available: $FREE / required: $NEED"
if (( FREE < NEED )); then echo "로컬 디스크 부족. --nodelist/--exclude로 다른 노드 지정"; exit 3; fi

WORK=$(mktemp -d "$LOCAL_BASE/ko-${SLURM_JOB_ID}-XXXXXX")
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
SCENES=$(ls "$WORK"/pilot/artifacts/datasets/*/scenes.jsonl | head -1)

python "$REPO/scripts/mi/attn_knockout.py" --model-path "$WORK/model" --lens-dir "$WORK/lens" \
  --pilot-dir "$WORK/pilot" --scenes "$SCENES" --out-dir "$WORK/out" "${EXTRA[@]}"
