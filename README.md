# How Do VLMs Process Hypothetical Changes to Visual Scenes?

경희대학교 자연언어학습(AI3003) 2026 가을 텀프로젝트 Team 5의 7B·8B 실험 코드와 결과다. 세 도형 중 두 도형의 위치를 바꾸라는 가정 지시가 주어지면, 모델이 어느 위치의 시각 정보를 읽어서 답하는지 분석했다.

## 최종 보고서와 실험 파일

| 보고서 | 실험 | 코드 | 저장된 결과 |
| --- | --- | --- | --- |
| §4 | 단일 교환 행동 평가 | [logit_lens.py](scripts/mi/logit_lens.py)에서 pilot 입력·응답 수집 | [7B](results/lens-full), [8B](results/job-220869) |
| §5.1.1, 그림 3 | 같은 이미지 내 지시문 activation patching | [act_patching.py](scripts/mi/act_patching.py) | [7B](results/job-220724), [7B·8B 비교](results/job-220871) |
| §5.1.1–5.1.2 | 서로 다른 이미지 사이 질문 패치와 질문 직전 시각 K/V 교체 | [rq1_steps56.py](scripts/mi/rq1_steps56.py), [Slurm](scripts/mi/rq1_steps56.sbatch) | 7B [Step 5](results/job-226889) · [Step 6](results/job-226890), 8B [Step 5](results/job-226891) · [Step 6](results/job-226892) |
| §5.2 | 7B 정답 색 linear probing | [probe_hidden.py](scripts/mi/probe_hidden.py) | [job-220466](results/job-220466) |
| §5.2, 표 4 | 7B·8B 오답 문항의 단일·이중 영역 차단 | [attn_knockout.py](scripts/mi/attn_knockout.py), [Slurm](scripts/mi/rq1_failure_recovery.sbatch) | `226962` · 7B [문항별 CSV](results/job-226962/qwen25/knockout.csv), [집계 JSON](results/job-226962/qwen25/recovery_summary.json) · 8B [문항별 CSV](results/job-226962/qwen3/knockout.csv), [집계 JSON](results/job-226962/qwen3/recovery_summary.json) |
| §5.2 | H↔R 참조 구간 activation patching | [rq2_patching.py](scripts/mi/rq2_patching.py), [analyze_rq2.py](scripts/mi/analyze_rq2.py) | [7B](results/job-223308), [8B](results/job-223309) |
| §5.3, 표 5 | 단일·연속·되돌리기 교환 행동 평가 | [rq3_behavior.py](scripts/mi/rq3_behavior.py), [Slurm](scripts/mi/rq3_behavior.sbatch) | [7B](results/job-226100), [8B](results/job-226101) |
| §5.3 | 8B의 두 교환 순서 비교 | [rq3_order.py](scripts/mi/rq3_order.py), [Slurm](scripts/mi/rq3_behavior.sbatch) | [job-226218](results/job-226218) |

보고서의 32B 실험은 팀원 작업본에서 관리한다.

## 결과 확인

작업별 결과 집계는 `summary.json` 또는 `recovery_summary.json`에 있다. 폴더 이름의 숫자는 Seraph 작업 번호다. `job_exit_code.txt`가 있는 작업은 파일에서 종료 상태를 확인할 수 있다. 작업 `226962`의 문항별 결과는 각 모델 폴더의 `knockout.csv`에 있다.

## Seraph에서 재실행

기존 `hyposcene` 환경과 로컬에 준비한 Qwen 모델이 필요하다. 서버의 7B `pilot-220358`과 8B `pilot-148096`을 사용한다. 모델 및 확인용 lens 작업 경로는 각 Slurm 파일에 정의되어 있다.

서버의 `/data/$USER/repos/hyposcene`에 `scripts/mi/`를 복사하고 사용자 환경에서 제출한다. 아래 명령은 GPU와 모델이 준비된 환경에서 소수 문항으로 확인하는 예시다.

```bash
cd "/data/$USER/repos/hyposcene"
mkdir -p logs
sbatch scripts/mi/rq1_steps56.sbatch qwen25 step5 smoke
sbatch scripts/mi/rq1_steps56.sbatch qwen3 step6 smoke
sbatch scripts/mi/rq3_behavior.sbatch qwen25 smoke
sbatch scripts/mi/rq3_behavior.sbatch qwen3 smoke order
```

출력은 `/data/$USER/results/hyposcene/job-<작업번호>/`에 저장된다.
