#!/usr/bin/env bash
#SBATCH --job-name=rq1-failure-recovery
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail

repo="/data/$USER/repos/hyposcene"
results="/data/$USER/results/hyposcene"
[[ "$PWD" == "$repo" ]] || { echo "Submit from $repo" >&2; exit 2; }
source "/data/$USER/anaconda3/etc/profile.d/conda.sh"
conda activate hyposcene
hostname
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c 'import torch; assert torch.cuda.get_device_properties(0).total_memory >= 23 * 1024**3, "24 GB GPU required"'

destination="$results/job-$SLURM_JOB_ID"
local_base="/local_datasets/$USER"
mkdir -p "$destination" "$local_base"
scratch=$(mktemp -d "$local_base/rq1-recovery-$SLURM_JOB_ID-XXXXXX")
mkdir -p "$scratch/out" "$scratch/tmp"
finish() {
    local status=$?
    trap - EXIT
    if cp -r "$scratch/out/." "$destination/"; then
        rm -rf -- "$scratch"
    else
        echo "Result copy failed. Local results: $scratch/out" >&2
        status=4
    fi
    echo "$status" > "$destination/job_exit_code.txt"
    echo "Results: $destination"
    exit "$status"
}
trap finish EXIT

export TMPDIR="$scratch/tmp" HF_HOME="$scratch/hf-cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

for profile in qwen25 qwen3; do
    case "$profile" in
        qwen25) model_name=Qwen2.5-VL-7B-Instruct; pilot_job=220358; lens_job=220464 ;;
        qwen3)  model_name=Qwen3-VL-8B-Instruct; pilot_job=148096; lens_job=220869 ;;
    esac
    echo "[model] $model_name"
    source_model="/data/$USER/models/$model_name"
    pilot="$repo/results/pilot-$pilot_job"
    lens="$results/job-$lens_job"
    work="$scratch/$profile"
    mkdir -p "$work/lens" "$work/pilot/artifacts/datasets" "$work/pilot/artifacts/behavior/runs"
    cp "$lens/"{meta.json,inputs.jsonl,items.jsonl} "$work/lens/"
    read -r run dataset < <(python -c 'import json, sys; from pathlib import Path; m=json.load(open(sys.argv[1])); print(m["run_id"], Path(m["dataset_root"]).name)' "$work/lens/meta.json")
    cp -a "$pilot/artifacts/behavior/runs/$run" "$work/pilot/artifacts/behavior/runs/"
    cp -a "$pilot/artifacts/datasets/$dataset" "$work/pilot/artifacts/datasets/"
    required=$(du -sLb "$source_model" | awk '{print $1}')
    available=$(df -B1 --output=avail "$local_base" | tail -1)
    if (( available < required + 1024**3 )); then
        echo "Insufficient local disk for $model_name." >&2
        exit 3
    fi
    cp -aL "$source_model" "$work/model"
    python "$repo/scripts/mi/attn_knockout.py" --failure-recovery --batch 6 \
        --model-path "$work/model" --lens-dir "$work/lens" --pilot-dir "$work/pilot" \
        --scenes "$work/pilot/artifacts/datasets/$dataset/scenes.jsonl" --out-dir "$scratch/out/$profile"
    rm -rf -- "$work/model"
done
