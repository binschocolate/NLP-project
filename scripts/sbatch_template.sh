#!/usr/bin/bash
#SBATCH -J vlm-hyp
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%A.out
##SBATCH -w moana-y4          # 노드 지정이 필요하면 앞의 # 하나 제거

# 제출 전: master에서 `conda activate vlmhyp` 후 레포 루트에서 `sbatch scripts/sbatch_template.sh`
# (sbatch는 제출 시점의 PATH를 물려받음)
# 처음 가는 노드라면 미리 srun으로 들어가서 conda init 해둘 것.
# 취소: scancel <JOBID>  / 확인: squeue

set -euo pipefail
source scripts/env.sh

echo "[job] $(date) host=$(hostname) commit=$(git rev-parse --short HEAD)"
which python
nvidia-smi --query-gpu=name,memory.total --format=csv

# ---- 실행할 작업 ----
python -m src.data.generate_scenes --config configs/default.yaml
# python -m src.eval.eval_behavior --config configs/default.yaml

exit 0
