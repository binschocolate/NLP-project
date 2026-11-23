#!/usr/bin/env bash
# GPU 노드에서 source 해서 사용: source scripts/env.sh
# 대용량 생성물은 노드 로컬 디스크(/local_datasets)에, 모델 캐시는 HF_HOME에 둔다.

export PROJECT_NAME=vlm-hyp
export LOCAL_ROOT=/local_datasets/$USER/$PROJECT_NAME
export HF_HOME=${HF_HOME:-/data/$USER/hf_cache}   # 모델 weight 캐시 (home 디렉터리에 두지 않음)
export TOKENIZERS_PARALLELISM=false

mkdir -p "$LOCAL_ROOT" "$HF_HOME" logs

echo "[env] host=$(hostname) LOCAL_ROOT=$LOCAL_ROOT HF_HOME=$HF_HOME"
