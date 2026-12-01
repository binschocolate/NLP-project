# AI 세션 온보딩

새 AI 세션(Claude, Codex, ChatGPT 등)이 이전 세션과 같은 맥락에서 바로 일을 이어받기 위한 안내다.
사람이 읽어도 된다. 맨 아래 프롬프트를 새 세션 첫 메시지로 붙여 넣으면 된다.

---

## 1. 맥락이 어디에 있나

| 위치 | 내용 | 비고 |
|---|---|---|
| GitHub `binschocolate/NLP-project` (private) `docs/` | **원본(source of truth)**. HANDOFF, progress, 개념 해설, 서버 요약 | Mac 경로 `~/Dev/kyunghee/NLP-project` |
| claude.ai Project "NLP project" 문서 `claude/*.md` | `docs/`의 사본 (HANDOFF, progress, concepts_and_figures, AI_ONBOARDING, seraph_handoff_summary, PROJECT_STATUS, plan_logit_lens) | Claude 세션은 Projects 도구로 읽기 |
| 분석 문서 (Claude Doc) https://claude.ai/artifact/4iWmP38DPrDUCq9ogYyfLK | 그림 포함 전체 분석. 1–5장 RQ1, 6장 RQ2 | 소유자 권한 필요. Claude Docs 도구로 편집, 그림은 PNG 업로드 |
| 셰라프 moana `/data/hisbulletp/` | 실험 코드 `repos/hyposcene/scripts/mi/`, 결과 `results/hyposcene/job-<번호>/`, 로그 `repos/hyposcene/logs/` | hidden 캐시(5GB 등)는 서버에만 |
| Mac `results/job-<번호>/` | 서버에서 받은 작은 결과 (csv, json, png) | `./sync_seraph.sh pull <번호>` |

## 2. 읽는 순서

1. `docs/HANDOFF.md`: 한눈에 보기, 용어, 레포 지도, 서버, 실험 실행법, 남은 일
2. `docs/progress.md`: 맨 위 "현재 상태" 표 → Log 최신 2–3개
3. `docs/concepts_and_figures.md`: O/V/H/R, 장면 패턴, 마지막 토큰, src, 실험 설계와 그림 읽는 법 (실제 문항 예시)
4. `docs/seraph_handoff_summary.md`: 서버 경로·규칙·이전 코드 수정
5. 필요할 때만: `docs/PROJECT_STATUS.md`(제안서 기준 RQ1–3 정의, related work. 진행 표는 오래됨), `docs/plan_logit_lens.md`(초기 계획)
6. 코드는 `scripts/mi/`. 실험별 파일 표는 HANDOFF 4장

## 3. 현재 상태 (2026-12-01)

- RQ1(7B·8B): 가설 (B) question transformation 지지. 교환 정보가 가정 문장 → 질문 토큰(7B 15–19, 8B 16–22층) → 마지막 토큰. 답 색은 원본 이미지 src 객체에서 읽고, 질문 위치 객체(y0)와 경쟁하다 지면 틀림
- RQ2(7B·8B): 참조 장면 선택(H/R)도 질문 뒤쪽 토큰으로 이동(7B 15–18, 8B 19–21층 완료). 8B 중간 층 역효과 미해결
- RQ3: 미착수. ① 향후 과제 ② 행동 실험만 ③ MI까지 중 최종 발표 일정 보고 결정
- 남은 핵심: RQ1 결론 문구(순수 B vs 혼합 구조, 팀원 "." 실험 확인), 32B 결과 프로토콜 확인(팀원 황혁수 담당), 최종 발표(15주차) · ICLR 형식 영어 보고서
- 역할: 7B·8B MI는 현빈, 32B는 팀원 황혁수

## 4. 작업 규칙 (사용자 지정)

**응답**
- 한국어, 짧고 직접적으로
- 사용자가 실행할 명령은 `[Mac]` / `[셰라프]`로 구분해서 복붙 가능한 코드 블록으로 준다
- git commit/push는 기본적으로 사용자가 직접 한다. 명령만 준다. 사용자가 명시적으로 올려 달라고 할 때만 직접 한다
- 설명은 실제 문항 예시를 들어서 한다(사용자가 선호). 기준 예시는 F017-A2 (concepts_and_figures.md 1장)

**결과 분석**
- 신뢰도 점검부터 한다: 샘플 수(행 수 = 쌍 × 위치 × 층), skip·NaN·실패, 기준선 정답률이 pilot(7B 42% / 8B 19%)과 맞는지, sanity(0층 ≈0, 마지막 층 = 1), 단일 seed 여부
- 가설 대비 **지지 / 반증 / 애매**로 판정한다. 예측은 sbatch 제출 전 progress.md Log에 적어 두고, 결과를 본 뒤 기준을 바꾸지 않는다
- 수치는 코드로 계산한다. 추정하지 않는다
- 제안서 수치(fixed subset 18문항)와 pilot 수치(720문항)를 섞지 않는다
- MI 비교 그룹은 문항 정답이 아니라 장면 패턴(full / second_only / none)으로 고른다

**셰라프 (어기면 사용 정지 위험)**
- master 노드에서는 sbatch 제출과 squeue/sacct만 한다. python·AI 에이전트·재귀 탐색 금지
- NAS(`/data`)에서 모델을 직접 로드하지 않는다. sbatch가 `/local_datasets`로 복사해서 쓴다
- 홈 디렉터리에 파일을 두지 않는다
- 제출은 반드시 `/data/hisbulletp/repos/hyposcene` 루트에서, 제외 노드 목록과 함께 한다(HANDOFF 6–7장)
- Claude 환경이면 `/seraph-gpu-server` 스킬을 참고한다(있다면 `gpu-result-analysis`, `next-experiment`도)

**문서 동기화**
- 결과를 기록할 때는 `docs/progress.md`(git)와 claude.ai Project `claude/progress.md`를 **같은 내용으로** 업데이트한다. HANDOFF도 같다
- 기록 형식: 날짜 · 작업 번호 · 노드 · 핵심 수치 · 판정 · 다음 할 일
- 분석 문서에 새 장을 넣을 때는 기존 형식(왜 했나 / 방법 / 신뢰도 / 그림 / 판정)을 따른다

## 5. 붙여넣을 프롬프트

아래를 새 세션 첫 메시지로 쓴다. `[이번 작업]` 부분만 바꾼다.

```text
자연언어학습 텀프로젝트(VLM 가정 장면 변화 MI 연구)를 이어서 한다.

[맥락 읽기]
1. 레포 binschocolate/NLP-project (Mac: ~/Dev/kyunghee/NLP-project)의 docs/AI_ONBOARDING.md를 먼저 읽고, 거기 "읽는 순서"대로 docs/HANDOFF.md → docs/progress.md(맨 위 "현재 상태" 표 + 최신 Log 2–3개) → docs/concepts_and_figures.md를 읽어.
   - claude.ai에서 "NLP project" 프로젝트에 붙어 있으면 같은 문서가 claude/*.md에 있어. Mac 폴더 접근이 필요하면 ~/Dev/kyunghee/NLP-project를 요청해.
2. 그림 포함 분석 문서: https://claude.ai/artifact/4iWmP38DPrDUCq9ogYyfLK (Claude Doc. 1–5장 RQ1, 6장 RQ2)
3. 다 읽으면 현재 상태와 남은 일을 3–5줄로 요약해서 나랑 맞춰본 뒤 시작해.

[서버]
셰라프 moana. 제출·경로 규칙은 HANDOFF 5–7장(Claude면 /seraph-gpu-server 스킬도). master에서 python 실행 금지, 모델은 NAS에서 직접 로드 금지, 홈에 파일 두지 않기. 제출은 /data/hisbulletp/repos/hyposcene 루트에서.

[작업 방식]
- 답은 한국어로, 짧고 직접적으로. 설명은 실제 문항 예시를 들어서.
- 내가 실행할 명령은 [Mac] / [셰라프]로 구분해서 복붙 가능한 코드로 줘.
- git commit/push는 내가 직접 할 테니 명령만 알려줘.
- 결과를 해석할 때는 신뢰도 점검부터 하고, 가설 대비 지지·반증·애매로 판정해. 수치는 코드로 계산해.
- 결과를 기록하면 docs/progress.md와 claude/progress.md(프로젝트)를 같은 내용으로 업데이트해.

[이번 작업]
(여기에 할 일)
```
