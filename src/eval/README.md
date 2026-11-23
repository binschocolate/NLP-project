# src/eval

Behavior 평가 (O / V / H / R 조건별 accuracy).

- 입력: `${LOCAL_ROOT}/scenes/qa_{fixed,full}.jsonl` (`src/data/generate_scenes.py`)
- 출력: 문항별 예측 → `${LOCAL_ROOT}/outputs/`, 조건별 요약 → `results/behavior_<model>_<tag>.csv`
- H 정확도는 `affected=True`(swap 대상 위치)와 전체를 둘 다 보고

TODO: `eval_behavior.py` — 제안 발표 때 쓴 baseline 코드를 이쪽으로 옮기기
