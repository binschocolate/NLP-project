#!/usr/bin/env bash
#SBATCH --job-name=rq1-steps56
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm-%j.out
set -euo pipefail

profile="${1:?usage: rq1_steps56.sbatch qwen25|qwen3 step5|step6 [full|smoke]}"
stage="${2:?Specify step5 or step6}"
mode="${3:-full}"
case "$mode" in smoke|full) ;; *) echo "Unknown mode: $mode" >&2; exit 2 ;; esac
case "$stage" in step5|step6) ;; *) echo "Unknown stage: $stage" >&2; exit 2 ;; esac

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
    raise SystemExit("RQ1 Steps 5–6 require a 24GB-class GPU.")
PY

test -f "$source_model/config.json"
for name in meta.json inputs.jsonl items.jsonl; do
    test -f "$lens/$name"
done
local_base="/local_datasets/$USER"
mkdir -p "$local_base"
model_bytes=$(du -sLb "$source_model" | awk '{print $1}')
free_bytes=$(df -B1 --output=avail "$local_base" | tail -1)
if (( free_bytes < model_bytes + 1024**3 )); then
    echo "Insufficient local disk for the model and 1 GiB of working space." >&2
    exit 3
fi

scratch=$(mktemp -d "$local_base/rq1-steps56-$SLURM_JOB_ID-XXXXXX")
mkdir -p "$scratch/out" "$scratch/tmp" "$scratch/lens"
export TMPDIR="$scratch/tmp" HF_HOME="$scratch/hf-cache" MPLCONFIGDIR="$scratch/tmp"
export XDG_CACHE_HOME="$scratch/tmp" TORCH_HOME="$scratch/tmp"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4
cp "$lens/"{meta.json,inputs.jsonl,items.jsonl} "$scratch/lens/"
cp -aL "$source_model" "$scratch/model"
python "$repo/scripts/mi/rq1_steps56.py" --stage "$stage" --mode "$mode" \
    --lens-dir "$scratch/lens" --pilot-dir "$pilot" --model-path "$scratch/model" --out-dir "$scratch/out"
