#!/usr/bin/env bash
# master 노드에서 실행 → GPU 노드 대화형 세션 (최대 4시간)
# 사용: bash scripts/srun_debug.sh            (아무 노드)
#       bash scripts/srun_debug.sh moana-y4   (노드 지정)
# 빈 노드 확인: slurm-gres-viz -i

NODE=${1:-}

srun --gres=gpu:1 \
     --cpus-per-gpu=8 \
     --mem-per-gpu=32G \
     -p debug_ce_ugrad \
     ${NODE:+-w $NODE} \
     --pty $SHELL
