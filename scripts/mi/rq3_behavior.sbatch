#!/usr/bin/env bash
#SBATCH --job-name=rq3-behavior
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail

profile="${1:?usage: rq3_behavior.sbatch qwen25|qwen3 smoke|full}"
mode="${2:?usage: rq3_behavior.sbatch qwen25|qwen3 smoke|full}"
experiment="${3:-complexity}"
case "$mode" in smoke|full) ;; *) echo "Unknown mode: $mode" >&2; exit 2 ;; esac
case "$experiment" in complexity|order) ;; *) echo "Unknown experiment: $experiment" >&2; exit 2 ;; esac
repo="/data/$USER/repos/hyposcene"
results="/data/$USER/results/hyposcene"
case "$profile" in
    qwen25)
        pilot="$repo/results/pilot-220358"
        lens="$results/job-220464"
        source_model="/data/$USER/models/Qwen2.5-VL-7B-Instruct"
        ;;
    qwen3)
        pilot="$repo/results/pilot-148096"
        lens="$results/job-220869"
        source_model="/data/$USER/models/Qwen3-VL-8B-Instruct"
        ;;
    *) echo "Unknown model: $profile" >&2; exit 2 ;;
esac

if [[ "$PWD" != "$repo" ]]; then
    echo "Submit from $repo." >&2
    exit 2
fi
destination="$results/job-$SLURM_JOB_ID"
mkdir -p "$destination"
scratch=
finish() {
    local status=$?
    trap - EXIT
    if [[ -n "$scratch" ]]; then
        if cp -r "$scratch/out/." "$destination/"; then
            rm -rf -- "$scratch"
        else
            echo "Result copy failed. Local results: $scratch/out" >&2
            status=4
        fi
    fi
    echo "$status" > "$destination/job_exit_code.txt"
    echo "Results: $destination"
    exit "$status"
}
trap finish EXIT

source "/data/$USER/anaconda3/etc/profile.d/conda.sh"
conda activate hyposcene
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
python - <<'PY'
import torch

if torch.cuda.get_device_properties(0).total_memory < 23 * 1024**3:
    raise SystemExit("RQ3 requires a 24GB-class GPU.")
PY
test -f "$source_model/config.json"
test -f "$lens/items.jsonl"
test -f "$lens/inputs.jsonl"
test -f "$lens/meta.json"

local_base="/local_datasets/$USER"
mkdir -p "$local_base"
model_bytes=$(du -sLb "$source_model" | awk '{print $1}')
free_bytes=$(df -B1 --output=avail "$local_base" | tail -1)
if (( free_bytes < model_bytes + 1024**3 )); then
    echo "Insufficient local disk for the model and 1 GiB of working space." >&2
    exit 3
fi

scratch=$(mktemp -d "$local_base/rq3-$SLURM_JOB_ID-XXXXXX")
mkdir -p "$scratch/out" "$scratch/tmp"
export TMPDIR="$scratch/tmp" HF_HOME="$scratch/hf-cache"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
python "$repo/scripts/mi/rq3_behavior.py" prepare --lens-dir "$lens" \
    --mode "$mode" --experiment "$experiment" --output "$scratch/out/manifest.jsonl"
cp -aL "$source_model" "$scratch/model"
if [[ -f "$source_model.REVISION" ]]; then
    cp "$source_model.REVISION" "$scratch/model.REVISION"
fi
python "$repo/scripts/mi/rq3_behavior.py" run --mode "$mode" --lens-dir "$lens" \
    --experiment "$experiment" \
    --pilot-dir "$pilot" --model-path "$scratch/model" \
    --manifest "$scratch/out/manifest.jsonl" --out-dir "$scratch/out"
