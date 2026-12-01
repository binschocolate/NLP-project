# 인수인계 (HANDOFF)

새로 합류한 사람이나 새 Claude 세션이 **이 파일 하나만 읽고** 현재 상황을 따라잡을 수 있게 정리한 문서다.
세부 기록은 [`progress.md`](progress.md)에 날짜순으로 있다.

---

## 1. 한눈에 보기

- **주제**: VLM에게 "원과 세모를 바꾸면 왼쪽은 무슨 색?"처럼 장면을 가정으로 바꿔 물을 때, 모델 내부에서 답이 어떻게 계산되는지 MI로 분석
- **RQ1**: (A) 바뀐 장면을 새로 만들어 읽나 vs (B) 질문을 "원본의 어느 객체를 읽을지"로 바꿔 원본 이미지에서 읽나
- **현재 결론 (Qwen2.5-VL-7B, Qwen3-VL-8B 둘 다)**: **(B)**
  1. 교환 정보가 가정 문장 → 질문 토큰으로 넘어감 (7B 15–19층, 8B 16–22층)
  2. 마지막 토큰이 원본 이미지에서 src 객체 색(y1, 정답)과 질문 위치 색(y0, 오답)을 둘 다 읽고 경쟁
  3. 틀리는 이유 = y0 경로가 이김. 정답 정보는 틀린 문제에도 있음 (y0 경로를 끊으면 7B 3%→100%, 8B 3%→77% 정답)
- **RQ2 결론 (11/26, H ↔ R patching)**: "바뀐 장면(H) vs 원래 장면(R)" 선택도 참조 문구 → 질문 뒤쪽 토큰으로 넘어감. 완료 층 7B 15–18, 8B 19–21 = RQ1 교환 정보 이동 완료와 같거나 1–4층 빠름. 질문 본문(qrest)은 잠깐 거치는 곳이고 20층대 이후 정보는 답 형식 지시·마지막 토큰 쪽. 8B 중간 층(12–16) 역효과는 미해결
- **RQ3** (복잡한 가정: sequential / swap-and-reverse): 미착수. 선택지 ① 향후 과제로만 ② 행동 실험만 ③ MI까지 — 최종 발표 일정 보고 결정 (8장)
- **지금 단계**: 실험 대부분 완료 → RQ1 결론 문구 확정, 최종 발표·ICLR 보고서
- **팀 분담**: 32B는 팀원(황혁수), 7B·8B MI는 현빈
- **그래프 포함 전체 분석 문서**: https://claude.ai/artifact/4iWmP38DPrDUCq9ogYyfLK (권한 필요)

## 2. 읽는 순서

1. 이 파일
2. [`progress.md`](progress.md) 맨 위 "현재 상태" 표 → 아래 Log 최신 항목 몇 개
3. [`concepts_and_figures.md`](concepts_and_figures.md) — 조건(O/V/H/R), 장면 패턴, 마지막 토큰, src, 실험별 설계와 그림 읽는 법 (실제 문항 예시)
4. [`seraph_handoff_summary.md`](seraph_handoff_summary.md) — 서버 경로·규칙·이전 세션 코드 수정 내역
5. AI 세션이면 [`AI_ONBOARDING.md`](AI_ONBOARDING.md) — 작업 규칙·도구·문서 동기화 방법
6. 필요할 때만: [`PROJECT_STATUS.md`](PROJECT_STATUS.md) (제안서 기준 연구 개요, 진행 표는 오래됨), [`plan_logit_lens.md`](plan_logit_lens.md) (초기 계획)

## 3. 용어

| 용어 | 뜻 |
|---|---|
| O / V / H / R / K | 원본 질문 / 실제로 바꾼 이미지 / 가정 질문 / 가정 문장 + 원래 장면 질문 / 교환 객체 자체의 색 |
| y0 | 질문 위치에 원래 있던 색 (교환 무시 = 오답) |
| y1 | 교환 후 그 위치의 색 (정답) |
| src 객체 | 교환되어 질문 위치로 오는 객체. 원본 이미지에서는 다른 자리 |
| Δ | logit(y1) − logit(y0). 양수면 정답 쪽 |
| 장면 패턴 | full(교환 완전 적용) / second_only·first_only(한 객체만 이동) / none(교환 무시). MI 비교 그룹 |
| transfer | patching 지표. (Δ_patched − Δ_X)/(Δ_Y − Δ_X). 1 = 바꿔 넣은 쪽 답으로 전환 |

## 4. 레포 지도 (GitHub `binschocolate/NLP-project`)

```
docs/
  HANDOFF.md              ← 이 파일
  progress.md             현재 상태 표 + 날짜별 실험 로그 (가장 중요)
  concepts_and_figures.md 개념·실험 설계·그림 해설 (예시 포함)
  AI_ONBOARDING.md        새 AI 세션용 시작 안내 + 붙여넣을 프롬프트
  seraph_handoff_summary.md  서버 경로·규칙·hyposcene 코드 수정 내역
  PROJECT_STATUS.md       제안서 기준 연구 개요
  plan_logit_lens.md      초기 실험 계획
scripts/mi/               실제 실험 코드 (서버 hyposcene/scripts/mi/와 동기화)
results/job-<번호>/       서버에서 받아온 작은 결과(csv, json, png)
sync_seraph.sh            Mac ↔ 서버 동기화
src/, configs/            초기 뼈대. 현재 실험에는 안 씀 (src/data/generate_scenes.py는 정리 대상)
```

### scripts/mi/ — 실험별 파일

| 실험 | 실행 코드 | 제출 스크립트 | 분석 |
|---|---|---|---|
| Logit lens (+ hidden 저장) | `logit_lens.py` | `logit_lens_qwen25.sbatch`, `logit_lens_qwen3.sbatch` | `analyze_lens.py` |
| Linear probing (7B) | `probe_hidden.py` | `probe_qwen25.sbatch` | 스크립트 안에서 그림 생성 |
| Attention knockout | `attn_knockout.py` | `knockout_qwen25.sbatch`, `knockout_qwen3.sbatch <lens작업번호>` | `analyze_knockout.py` |
| Activation patching (RQ1) | `act_patching.py` | `patching_qwen25.sbatch`, `patching_qwen3.sbatch <lens작업번호>` | (그래프는 노트북식 코드로 생성) |
| H↔R patching (RQ2) | `rq2_patching.py` | `rq2_patching.sbatch <qwen25\|qwen3> <smoke\|full>` | `analyze_rq2.py` (7B vs 8B 그림, 층 전환 표) |

공통: 모든 sbatch는 `smoke`(소량) / `full` 인자. 모델은 NAS에서 `/local_datasets`로 복사 후 로드.

### results/ — 작업 번호 색인

| 작업 | 모델 | 실험 | 주요 파일 |
|---|---|---|---|
| 220358 | 7B | 행동 pilot | (서버 `hyposcene/results/pilot-220358/`) |
| 148096 | 8B | 행동 pilot | (서버 `hyposcene/results/pilot-148096/`) |
| lens-full (220464) | 7B | logit lens | `analysis/summary.csv`, `logit_lens_qwen25_7b.png` |
| 220466 | 7B | probing | `probe.csv`, `probe_qwen25_7b.png` |
| 220680 | 7B | knockout | `knockout_summary.csv`, `knockout_qwen25_7b.png`, `knockout_7b_last.png` |
| 220724 | 7B | patching | `patching_summary.csv`, `patching_qwen25_7b.png` |
| 220869 | 8B | logit lens | `lens.npz`, `lens_7b_vs_8b.png` |
| 220871 | 8B | patching | `patching.csv`, `patching_7b_vs_8b.png` |
| 222883 | 8B | knockout | `knockout_summary.csv`, `knockout_7b_vs_8b.png` |
| 223308 / 223309 | 7B / 8B | RQ2 H↔R patching | `rq2_patching.csv`, `rq2_summary_7b.csv`(223308), `rq2_summary_8b.csv`·`rq2_transitions.csv`·`rq2_7b_vs_8b.png`(223309) |

7B hidden state 캐시(약 5GB)는 서버 `results/hyposcene/job-220464/hidden.npy`에만 있다.

## 5. 서버(셰라프 moana)

| 항목 | 경로 |
|---|---|
| 실험 코드 | `/data/hisbulletp/repos/hyposcene/scripts/mi/` |
| 결과 | `/data/hisbulletp/results/hyposcene/job-<번호>/` |
| 로그 | `/data/hisbulletp/repos/hyposcene/logs/slurm-<번호>.out` |
| 모델 | `/data/hisbulletp/models/{Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct}` |
| 행동 pilot | `/data/hisbulletp/repos/hyposcene/results/pilot-{220358,148096}/` |

규칙 (어기면 사용 정지 위험)
- master 노드에서는 sbatch 제출과 squeue/sacct만. python·AI 에이전트·재귀 탐색 금지
- NAS(`/data`)에서 모델을 직접 로드하지 않음. sbatch가 `/local_datasets`로 복사해서 씀
- 홈 디렉터리에 파일 두지 않음

## 6. 실험 한 번 돌리는 법

```bash
# [Mac] 코드 수정 후 서버로
cd ~/Dev/kyunghee/NLP-project && ./sync_seraph.sh push

# [셰라프] 반드시 hyposcene 루트에서 제출 (로그가 logs/에 쌓임)
cd /data/hisbulletp/repos/hyposcene
EX=moana-u1,moana-u2,moana-u3,moana-u4,moana-u8,moana-y5,moana-y6,moana-y7
sbatch --exclude=$EX scripts/mi/<파일>.sbatch <인자>
squeue -u hisbulletp                                     # 대기 PD / 실행 R
grep -E "run|Error" logs/slurm-<번호>.out | tail -3      # 진행 확인
sacct -j <번호> --format=JobID,State,Elapsed,ExitCode     # COMPLETED 0:0이면 성공

# [Mac] 결과 받기
./sync_seraph.sh pull <번호>
```

## 7. 자주 겪은 문제

| 증상 | 원인 | 대응 |
|---|---|---|
| 몇 초 만에 FAILED, "로컬 디스크 부족" | y5(6.5GB)·y7(3.7GB) 로컬 디스크 부족 | 제외 목록에 추가 (위 EX) |
| "24GB급 GPU 필요" | u 노드(RTX A2000 12GB) | u1–u8 제외 |
| exit 127 | y6 conda 문제 | y6 제외 |
| `AssertionError ... diff` (Qwen3) | bf16 오차가 검증 허용치 초과 | 허용치 완화 완료 (lens 0.5, knockout 4.0) |
| `Unable to open file scripts/mi/...` | hyposcene 루트가 아닌 곳에서 제출 | `cd /data/hisbulletp/repos/hyposcene` |
| 오래 PD (Resources) | 24GB GPU 노드(r4, y1–y3) 만석 | `squeue -j <번호> --start`로 예상 시각 확인 |
| 노드 상태 확인 | | `sinfo -p batch_ce_ugrad -N -o "%N %T %G"` |

drained/down (11/23 기준): r1, r2, r3, r5, y4, y6. 사용 가능 24GB: r4, y1, y2, y3.

## 8. 남은 일

- [x] RQ2 결과(223308, 223309) pull → 분석 (11/26, 분석 문서 6장)
- [ ] RQ2 8B 중간 층 역효과 대조군 (다른 장면 R / 평균 activation 패치) — 선택
- [ ] RQ3 범위 결정: ① 향후 과제 ② 행동 실험만(새 문항 생성 → 7B·8B pilot) ③ MI까지. ②는 서버 hyposcene 데이터셋 생성 코드를 Mac으로 가져와 연산 추가부터
- [ ] 분석 문서 제목을 RQ1·RQ2로 변경
- [ ] 팀원 "." 실험 세부 확인 (progress.md Open Issues)
- [ ] RQ1 결론 문구 확정: 순수 (B) vs "가정 장면을 부분적으로 만들지만 답은 원본에서 읽는" 혼합 구조
- [ ] 미해결: 중간 층 질문→가정 문장 차단 시 오히려 정답 증가 (7B·8B 공통)
- [ ] 최종 발표(15주차) · ICLR 형식 보고서
