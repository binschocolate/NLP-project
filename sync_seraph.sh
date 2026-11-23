#!/usr/bin/env bash
# Mac ↔ 셰라프 동기화 (Mac 터미널에서 실행, ssh 설정의 'moana' 사용)
#   ./sync_seraph.sh push              Mac scripts/mi/  → 셰라프 hyposcene/scripts/mi/
#   ./sync_seraph.sh pull <작업번호>    셰라프 results/hyposcene/job-<번호>/ → Mac results/job-<번호>/ (100MB 초과 파일 제외)
#   ./sync_seraph.sh pull <작업번호> --all   큰 파일까지 전부
set -euo pipefail
HOST=moana
REPO_LOCAL="$(cd "$(dirname "$0")" && pwd)"
REMOTE_MI=/data/hisbulletp/repos/hyposcene/scripts/mi/
REMOTE_RESULTS=/data/hisbulletp/results/hyposcene

case "${1:-}" in
  push)
    ssh "$HOST" "mkdir -p $REMOTE_MI"
    rsync -av --exclude '__pycache__' "$REPO_LOCAL/scripts/mi/" "$HOST:$REMOTE_MI"
    ;;
  pull)
    JOB="${2:?작업번호를 입력: ./sync_seraph.sh pull 220466}"
    DEST="$REPO_LOCAL/results/job-$JOB"
    mkdir -p "$DEST"
    if [ "${3:-}" = "--all" ]; then
      rsync -av "$HOST:$REMOTE_RESULTS/job-$JOB/" "$DEST/"
    else
      rsync -av --max-size=100m "$HOST:$REMOTE_RESULTS/job-$JOB/" "$DEST/"
    fi
    echo "→ $DEST"
    ;;
  *)
    sed -n '2,5p' "$0"; exit 1 ;;
esac
