#!/usr/bin/env bash
# GPU 노드에서 1회 실행 (master 금지). conda는 /data/$USER/anaconda3 에 설치되어 있다고 가정.
# 사용: bash scripts/setup_env.sh
set -euo pipefail

ENV_NAME=vlmhyp
CONDA_ROOT=/data/$USER/anaconda3

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "GPU 노드가 아님. 먼저 bash scripts/srun_debug.sh 로 GPU를 할당받을 것." >&2
  exit 1
fi

source "$CONDA_ROOT/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^$ENV_NAME "; then
  conda create -y -n "$ENV_NAME" python=3.10
fi
conda activate "$ENV_NAME"

# RTX 3090 / CUDA 12.x 기준. 노드 드라이버에 맞게 cu 버전 조정
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

python - <<'EOF'
import torch, transformers
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print("transformers", transformers.__version__)
EOF
