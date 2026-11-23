#!/usr/bin/env bash
#SBATCH --job-name=prep-qwen25
#SBATCH --partition=batch_ce_ugrad
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm-%j.out
# 용도: (1) Qwen3 pilot 148096 오류 분석, (2) Qwen2.5-VL-7B 다운로드
# 셰라프 위치: /data/hisbulletp/repos/hyposcene/scripts/slurm/prep_qwen25.sbatch
# 제출: cd /data/hisbulletp/repos/hyposcene && mkdir -p logs && sbatch scripts/slurm/prep_qwen25.sbatch
set -uo pipefail
source /data/$USER/anaconda3/etc/profile.d/conda.sh && conda activate hyposcene
cd /data/$USER/repos/hyposcene
hostname

echo "===== (1) Qwen3 pilot 오류 분석"
cd results/pilot-148096
python scripts/analyze_run.py artifacts/behavior/runs/qwen3-new-pilot-f495606c04 \
  --eval ev-b294d909b4 > analyze_qwen3_148096.txt 2>&1
echo "analyze exit=$?"
cd /data/$USER/repos/hyposcene

echo "===== (2) Qwen2.5-VL-7B 다운로드"
export HF_HOME=/data/$USER/cache/huggingface
M=/data/$USER/models/Qwen2.5-VL-7B-Instruct
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "$M"
echo "download exit=$?"
head -1 "$M/.cache/huggingface/download/config.json.metadata" > "$M.REVISION"
cat "$M.REVISION"
du -sh "$M"
