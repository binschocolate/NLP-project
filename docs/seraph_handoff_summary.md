# 셰라프 hyposcene 실험 인수인계 요약

원본 인수인계 문서(Mac): `~/.codex/.chatgpt-projects/g-p-6ab1e7900c5c81919fc20b39d1c60bc4/outputs/seraph_handoff/README.md`
(보고서 사본, sbatch, config, `analyze_run.py` 포함. 서버에는 업로드 안 함)

> 참고 기록일 뿐, 앞으로의 실험을 이 방식대로 하라는 뜻은 아님.

## 위치

| 항목 | 경로 / 값 |
|---|---|
| 사용자 / 제출 노드 | `hisbulletp` / `moana-master` |
| 코드·설정 | `/data/hisbulletp/repos/hyposcene` |
| conda | `/data/hisbulletp/anaconda3`, env `hyposcene` |
| Qwen3 모델 | `/data/hisbulletp/models/Qwen3-VL-8B-Instruct` (revision `0c351dd0…`) |
| 실행 설정 | `configs/experiments/behavior_v1_qwen3vl8b_new.yaml` |
| 배치 | `scripts/slurm/hyposcene_new.sbatch` (`smoke`/`pilot`만 지원) |
| 결과 압축본 | `batch_results/pilot-148096.tgz` (3.4M, 모델 미포함) |
| 해제된 결과 | `results/pilot-148096` (11/16 해제 확인) |
| 보고서 | `…/artifacts/behavior/runs/qwen3-new-pilot-f495606c04/eval/ev-b294d909b4/report.md` |

- 실제 실행 최종 코드는 **148096 압축본의 src/configs**. Mac `~/Downloads/hyposcene`은 최종본 아님(`_new.yaml`, `qwen3_vl.py` 수정 누락) → 덮어쓰지 말 것
- 배치는 NAS → `/local_datasets/hisbulletp/hyposcene-<jobid>-*`로 복사 후 실행, 끝나면 tgz로 NAS 보관하고 로컬 삭제. 보고서 속 `/local_datasets` 경로는 영구 경로 아님

## 저장 규칙 (2026-11-16 확정)

`/data/hisbulletp/` 기존 폴더: anaconda3, cache, checkpoints, datasets, enroot-cache, models, repos, results, tmp, tools, venvs

| 무엇 | 경로 |
|---|---|
| 모델 weight | `/data/hisbulletp/models/<모델명>` (+ `<모델명>.REVISION`) |
| HF 캐시 | `HF_HOME=/data/hisbulletp/cache/huggingface` (home 금지) |
| 코드 + behavior 결과 | `/data/hisbulletp/repos/hyposcene/` (`batch_results/*.tgz`, `results/<run>/`) — hyposcene 스크립트 전제 |
| activation 캐시 등 GB 단위 산출물 | `/data/hisbulletp/results/hyposcene/job-<jobid>/` — 기존 `results/<프로젝트>/job-<id>` 관례, 레포 밖에 두어 Remote-SSH 부하 방지 |
| 실행 코드 위치 | 당분간 `repos/hyposcene`에서 실행. NLP-project(GitHub)에 통합 후 `repos/NLP-project`로 이전 |
| 실행 중 작업 폴더 | `/local_datasets/hisbulletp/...` (작업 끝나면 삭제) |

- `results/pilot-148096`은 이미 해제되어 있음 (2026-11-16 확인)
- `qwen2_5_vl.py` backend와 원 작업자 Qwen2.5 설정 `behavior_v1.yaml` 존재. Qwen2.5-VL-7B 모델은 아직 미다운로드

## 실행 환경
RTX 3090 24GB × 1, Python 3.10, torch 2.6.0+cu118, transformers 4.57.1, bf16, sdpa, greedy, max_new_tokens 16, 이미지 672×224 (리사이즈 없음)

## 코드 수정
- `_new.yaml`: baseline 항목 제거, `experiment_id=behavior_v1_qwen3_new`, `run_prefix=qwen3-new-`
- `src/hyposcene/models/qwen3_vl.py`: `use_model_defaults=False`를 생성 설정 검사와 `model.generate` 두 곳에 추가 (transformers 4.57.1이 `do_sample=True` 재적용하는 문제)

## 실행 이력
| Job | 결과 |
|---|---|
| 148092 smoke | 실패 — 생성 설정 오류 |
| 148093 smoke | 성공 (5장면, 300문항) |
| 148095 pilot | 로컬 디스크 부족으로 모델 복사 전 중단 |
| **148096 pilot** | **COMPLETED, moana-y3, 22분 25초** |

## 데이터 / 조건
- 120 family(6색 중 3색 배정) × 6배치 = 720장면, split discovery 72 / validation 24 / test 24 family
- pilot = discovery 20 family, 120장면, 7,200 논리 문항 (고유 입력 3,996)
- 프롬프트 `behavior_en_v1`: 위치 단어 left/center/right, "Imagine swapping the positions of the {shape_a} and the {shape_b}, while keeping each object's color and shape unchanged." + 질문 + "Answer with one English color word only."

| 조건 | 의미 | 문항 |
|---|---|---|
| O | 원본 위치 색 | 360 |
| V | 실제 교환 이미지 위치 색 | 1080 |
| B | 원본 도형 색 | 360 |
| H | 원본 + 가정 교환, 교환 후 위치 색 | 1080 |
| R | 원본 + 가정 교환, 원래 위치 색 | 1080 |
| K | 원본 + 가정 교환, 도형 색 유지 | 1080 |
| H_text / R_text | 이미지 없이 같은 문구 (장면 설명 없음) | 1080 / 1080 |

주 지표: H 변경 위치 720문항.

## 결과
결과 표는 [`progress.md`](progress.md) 참고. 핵심: Qwen3-VL-8B는 실제 교환 이미지(V)는 100%지만, 말로 지시한 교환(H 변경 위치)은 18.9%이고 오답은 전부 원래 답(y0) 고수.
Qwen2.5 결과(42.5%)는 원 작업자 보고서 — 우리 셰라프 재실행 기록 아님.

## 하지 않은 것
- hidden state 수집, probing, activation patching 기록 없음 (`mi_candidates.jsonl`은 후보 문항 목록일 뿐)
- validation/test 평가 없음
