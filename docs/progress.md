# Progress Log

결과 기록 시: 날짜 · commit hash · config · 노드 · 핵심 수치 · 다음 할 일

관련 문서
- 연구 개요(제안서 기준): [`PROJECT_STATUS.md`](PROJECT_STATUS.md)
- 셰라프 기존 실험 인수인계 요약: [`seraph_handoff_summary.md`](seraph_handoff_summary.md)
- 현재 실험 계획(activation 캐싱 + logit lens): [`plan_logit_lens.md`](plan_logit_lens.md)

## 새 세션 빠른 시작 (여기부터 읽기)
- 연구: VLM이 가정 교환 질문("A와 B를 바꾸면 왼쪽은 무슨 색?")을 어떻게 푸는지 MI로 분석. RQ1 (A) 바뀐 장면 생성 vs (B) 질문 변환
- 현재 결론: 7B·8B 모두 (B) — 교환 정보가 가정 문장 → 질문 토큰(7B 15–19층, 8B 16–22층) → 마지막 토큰, 답 색은 원본 이미지 src 객체에서 직접 읽음. 실패 = 질문 위치를 글자 그대로 읽는 y0 경로와의 경쟁에서 짐
- RQ2(H↔R patching, 11/26 분석): 참조 장면 선택(H/R)도 참조 문구 → 질문 뒤쪽 토큰으로 넘어감. 완료 7B 15–18층, 8B 19–21층 = RQ1 교환 정보 이동 완료 층과 같거나 조금 앞섬, 시작은 3–7층 빠름. 32B는 팀원 담당
- 전체 분석 문서(그래프 포함): https://claude.ai/artifact/4iWmP38DPrDUCq9ogYyfLK
- 개념·그림 해설(예시 포함): [`concepts_and_figures.md`](concepts_and_figures.md). 새 AI 세션은 [`AI_ONBOARDING.md`](AI_ONBOARDING.md)부터
- 서버: 셰라프 moana, 코드 `/data/hisbulletp/repos/hyposcene/scripts/mi/`, 결과 `/data/hisbulletp/results/hyposcene/job-<번호>/`. 노드·경로 규칙은 [`seraph_handoff_summary.md`](seraph_handoff_summary.md)
- 동기화: Mac `./sync_seraph.sh push` (scripts/mi → 서버), `./sync_seraph.sh pull <작업번호>` (결과 → Mac `results/job-<번호>/`)
- 제출은 반드시 hyposcene 루트에서: `cd /data/hisbulletp/repos/hyposcene && sbatch --exclude=moana-u1,moana-u2,moana-u3,moana-u4,moana-u8,moana-y5,moana-y6,moana-y7 scripts/mi/<파일>.sbatch ...`

---

## 현재 상태 (2026-12-01)

| 단계 | 상태 | 비고 |
|---|---|---|
| 주제 선정 / RQ 정의 / related work | ✅ | |
| 중간 제안 발표 (2026-10-29) | ✅ | |
| 셰라프 `hyposcene` 환경 구축 | ✅ | 이전 Codex 세션. `/data/hisbulletp/repos/hyposcene` |
| Qwen3-VL-8B behavior pilot (Slurm 148096) | ✅ | H 변경 위치 18.9% |
| Qwen2.5-VL-7B behavior pilot (Slurm 220358) | ✅ | H 변경 위치 42.1% — 원 작업자 42.5% 재현 |
| Qwen2.5-VL-32B behavior | 🔄 | 팀원(황혁수)이 시도, "다 맞춘다"고 보고. 정식 프로토콜 검증 필요 |
| NLP-project 레포 | ✅ | GitHub push 완료 (첫 커밋 95bc9c9, 11/23) |
| `hyposcene` 코드를 레포로 통합 | ⬜ | 148096 압축본의 src/configs 기준 |
| 기존 결과 오류 분석 (`analyze_run.py`) | ✅ | 11/16, Qwen3 148096 |
| Qwen2.5-VL-7B 다운로드 / 생성 설정 수정 | ✅ | 11/16 |
| Qwen2.5-VL-7B smoke(220277) → pilot(220358) | ✅ | 11/16~17, `hyposcene_qwen25.sbatch` |
| Activation 캐싱 + logit lens (Qwen2.5-VL-7B) | ✅ | 11/17, job 220464. hidden 캐시는 서버 `results/hyposcene/job-220464/` |
| Linear probing (캐시된 activation) | ✅ | 11/17, job 220466 — A/B 판별 불가 (재료 정보만 확인) |
| Attention knockout | ✅ | 11/18, job 220680 — (B) 지지: 마지막 토큰이 이미지에서 src·질문위치 객체 색을 직접 읽고 경쟁 |
| Activation patching (knockout 결론 확인) | ✅ | 11/18, job 220724 — 교환 정보 경로: 가정 문장(~15층) → 질문 토큰(15–19층) → 마지막 토큰(19–26층) |
| RQ1 7B 결론 정리 | ✅ | 팀미팅 브리프 Doc (claude.ai artifact 7hiB6LHRZYEAgPe5VQszqL) |
| Qwen3-VL-8B logit lens | ✅ | 11/18, job 220869 (lens 허용치 수정 후) |
| Qwen3-VL-8B activation patching | ✅ | 11/18, job 220871 — 7B와 같은 경로, 전환 16–22층 |
| Qwen3-VL-8B attention knockout | ✅ | 11/22, job 222883 — 7B 결론 재현: y0 경로 차단 시 none 장면 3%→77% |
| Qwen2.5-VL-32B MI 비교 | ⬜ | 팀원과 분담 결정 필요 |
| RQ1 causal 실험 설계 / 32B 분석 | ⬜ | 담당: 팀원 |
| RQ2 H↔R patching | ✅ | 7B 223308, 8B 223309. 11/26 분석 — 참조 선택은 post_ref로 7B 15–18층, 8B 19–21층에 이동 완료(RQ1과 같거나 1–4층 앞섬). 8B 중간 층 역효과 미해결 |
| RQ3 | ⬜ | 미착수. ① 향후 과제 ② 행동 실험만 ③ MI까지 중 최종 발표 일정 보고 결정 (12/01 Log) |
| 최종 발표 (15주차, 12월) / ICLR 보고서 | ⬜ | |

## 역할 분담 (2026-11-11 결정)
- **팀원(황혁수):** Qwen2.5-VL-32B 분석, 다른 32B급 모델 비교, RQ1 causal 실험 설계
- **현빈:** Qwen2.5-VL-7B activation 캐싱 + logit lens (RQ1 인과 실험의 기반 도구). 32B로 이식 가능하게 작성
- 모델 크기 비교 behavior(scale sweep)는 32B 실행 방식 맞춘 뒤 진행 — 보고서 Figure 1 후보

## Open Issues
- [x] 셰라프에 `pilot-148096.tgz` 존재, `results/pilot-148096` 해제됨 (11/16)
- [ ] 레포 `src/data/generate_scenes.py`(제안서 기준 초안, O/V/H/R만)는 `hyposcene`과 비교 불가 → 제거 또는 보관 결정
- [ ] 팀원 32B 결과: `hyposcene` pilot 프로토콜(`behavior_en_v1`, greedy, max 16 tokens)과 같은지, H 변경 위치 720 기준인지 확인
- [ ] 제안서 수치(fixed subset 18문항, Qwen2.5 H 52.8%)와 pilot 수치(720문항, 42.5%)를 섞지 말 것
- [ ] Gemma 실행 경로/작업번호 미확인
- [ ] 팀원 "." patching: 가정 문장 끝 "." 토큰 하나만 바꿨는지, 가정 문장 전체를 바꿨는지 확인. "."만으로 답이 바뀌면 (A) 근거가 강해짐. 층별 효과가 어느 층에서 끊기는지(우리 hyp patching은 20층)도 비교
- [ ] 팀원 가정1↔가정2 교체: 일부 위치만 다른 두 가정(예: 왼↔가운데 vs 왼↔오)으로 "." 값을 이식했을 때 위치별로 어느 가정을 따르는지(장면 통째 vs 위치별 표현). 이식한 층과 같은 층에서 읽으면 자명 → 뒤 층 probe 또는 질문 붙여 최종 답까지 확인
- [ ] RQ2 8B 중간 층 역효과: R→H post_ref를 12–16층에 넣으면 H 오답 149쌍 중 43–57%가 y1로 바뀜(transfer −0.95). R 특이적인지, 아무 교란이나 y0 지름길을 약화시키는지 → 다른 장면 R / 평균 activation 패치 대조군. 7B·8B knockout의 "중간 층 qspan→hyp 차단 시 정답 증가"와 같은 층대
- [ ] 팀원 "." probing: 가정 장면 정확도가 "원래 장면 + 교환 쌍" 기준선보다 높은지, 교환 무시(none) 장면에서도 읽히는지, probe 방향 인과 확인

---

## Log

### 2026-12-01 (문서 정리 · RQ3 범위 논의)
- 11/27–30 세션에서 설명한 내용을 [`concepts_and_figures.md`](concepts_and_figures.md)로 정리: 조건 O/V/H/R, 장면 패턴(실제 7B 문항 예시), 마지막 토큰 위치, src, logit lens·probing·knockout·patching 설계와 그림 1–3 읽는 법
  - 장면 패턴 재계산 확인: `results/lens-full/items.jsonl`(7B)에서 (장면, 연산) 360개를 분류하면 full 37 / second_only 200 / first_only 29 / none 94로 pilot 표와 일치. 도형 위치는 같은 장면의 세 연산이 바꾸는 위치의 교집합으로 복원
- 새 AI 세션용 [`AI_ONBOARDING.md`](AI_ONBOARDING.md) 추가 (읽는 순서, 작업 규칙, 문서 동기화, 붙여넣을 프롬프트). HANDOFF RQ2·RQ3·남은 일 갱신, README 실행 안내를 실제 구조(hyposcene + scripts/mi)에 맞춤
- RQ3 범위: 데이터셋이 single swap뿐이라 sequential / swap-and-reverse 문항을 새로 만들어야 함. 7B 42%·8B 19%라 복잡한 가정은 MI 대조군(맞힘 vs 틀림)이 부족할 수 있음
  - ① 향후 과제로만 (보고서 Future Work) ② 행동 실험만 (문항 생성 → 7B·8B pilot → 조건별 정답률·오답 유형) ③ MI까지 (1주+)
  - 추천: ①, 시간 있으면 ②. swap-and-reverse는 (B) "어느 객체를 읽을지" 계산과 바로 연결됨. ②는 서버 hyposcene 데이터셋 생성 코드를 Mac으로 가져오는 것부터
- 다음: RQ1 결론 문구 확정(순수 B vs 혼합 구조, 팀원 "." 실험 확인), 32B 프로토콜 확인, 최종 발표·ICLR 보고서

### 2026-11-26 (RQ2 H↔R patching 분석)
- 결과 pull: Mac `results/job-223308/`, `results/job-223309/` (rq2_patching.csv, rq2_meta.json)
- 분석 `scripts/mi/analyze_rq2.py` → `results/job-223308/rq2_summary_7b.csv`, `results/job-223309/` (rq2_summary_8b.csv, rq2_transitions.csv, rq2_7b_vs_8b.png). 분석 문서(artifact 4iWmP38DPrDUCq9ogYyfLK) 6장 추가
- 신뢰도: 두 작업 400쌍 전부 실행(skip 0, exit 0, 행 수 = 400×4×층수). |Δ_Y−Δ_X| < 1 제외(7B 10쌍, 8B 8쌍; 8B NaN 144행 = 4쌍). 기준선 R 99.5–100%, H 7B 43% / 8B 22% (pilot 42/19%와 일치). 분모 부호 98–99% 일관. 0층 ≈0, 마지막 층 post_ref·last = 1.0. 단일 seed, 방향당 200쌍
- 층 비교 (중앙값 transfer가 0.5 / 0.9를 처음 넘는 층)

| 모델 · 방향 | post_ref L50 / L90 | last L50 | RQ1 qspan L50 / L90 | RQ1 last L50 |
|---|---|---|---|---|
| 7B · R→H | 14 / 15 | 20 | 18 / 19 | 21 |
| 7B · H→R | 13 / 18 | 20 | 18 / 19 | 21 |
| 8B · R→H | 18 / 19 | 21 | 21 / 22 | 23 |
| 8B · H→R | 14 / 21 | 23 | 21 / 22 | 23 |

- 판정 (예측: 참조 선택이 RQ1과 비슷한 층에서 qrest로 이동, 20층대 이후 qrest·post_ref ≈1)
  - 참조 문구 → 뒤쪽 토큰 이동: **지지**. post_ref 7B 11–13층·8B 12–14층부터 상승, 7B 18층·8B 21층에 1. 행동: H 정답 쌍에서 H→R post_ref 패치 시 R이 y1 답하는 비율 7B 17층 47% → 20층 100%, 8B 19층 46% → 24층 100%
  - RQ1과 같은 층: **부분 지지**. 완료(L90)는 같거나 1–4층 빠름, 시작(L50)은 3–7층 빠름. H→R(바뀐 장면 선택)이 R→H보다 늦게 끝나 RQ1 완료 층에 더 가까움 (7B 18 vs 15, 8B 21 vs 19)
  - 20층대 이후 qrest ≈1: **반증**. qrest는 일시적 경유지(7B 15–17층 0.47–0.65, 8B 15–19층 0.83) → 7B 21층·8B 23층부터 ≈0. 이후 선택 정보는 답 형식 지시·마지막 토큰 쪽(post_ref 1, last 0.85–0.88). RQ1 qspan=1도 마지막 토큰 포함 값이라 같은 주의 필요
  - last 단계: RQ1과 일치 (L50 7B 20, 8B 21–23)
  - ref_end(참조 문구 끝 ","): 7B 7–10층(H→R 최대 0.80), 8B 7–15층(H→R 최대 1.30)에 효과, 18–19층부터 0 → 참조 문구 요약 지점
- 미해결: 8B R→H post_ref·qrest 12–16층 패치에서 transfer 음수(15층 −0.95). H 오답 149쌍 중 14–15층 43–57%가 y1로 바뀜. 7B는 거의 없음(qrest 12층 24% 최대). knockout의 중간 층 역효과와 같은 층대 → Open Issues
- 종합: 참조 선택(H/R)과 교환 내용 모두 텍스트 쪽에서 중간 층에 질문 뒤쪽 토큰으로 모이고, 마지막 토큰이 이미지를 읽기 전(7B ~20, 8B ~21층)에 확정 → (B) 그림과 일관. 포인터 vs 색 구분은 patching만으로 불가
- 다음: 8B 역효과 대조군(다른 장면 R / 평균 activation 패치), HANDOFF RQ2 항목 갱신, 최종 보고서용 RQ1+RQ2 통합 그림

### 2026-11-23 (RQ2 H↔R patching 준비)
- `scripts/mi/rq2_patching.py` + `rq2_patching.sbatch <qwen25|qwen3> <smoke|full>`
  - H("After the imagined swap,")와 R("In the original image, before the imagined swap,")은 참조 문구만 다름. 같은 장면·연산·질문 위치(답이 바뀌는 위치) 쌍
  - 방향 R→H, H→R 각 200쌍. 이식 위치: ref_end(참조 문구 마지막 토큰), qrest(질문 본문), post_ref(참조 문구 뒤 전체), last. 뒤쪽 토큰은 끝에서 정렬
  - 지표 Δ = logit(y1) − logit(y0), transfer = (Δ_p − Δ_X)/(Δ_Y − Δ_X)
  - 예측: 참조 선택이 "src vs 질문 위치 객체" 포인터로 바뀌어 RQ1과 비슷한 층(7B 15–19)에서 질문 토큰으로 이동
- smoke 223202 y5 로컬 디스크 부족(6.5GB) 실패 → y5 제외. 223204 대기 길어 취소, full 직접 제출: 7B 223207, 8B 223208 → 둘 다 y7 로컬 디스크 부족(3.7GB)으로 실패 → y7 제외하고 재제출: 7B 223308, 8B 223309
- 노드 상황(11/23): r1·r2·r5·y6 drained, r3·y4 down, y5 디스크 부족, 나머지는 타 사용자 장기 작업. 제외 목록 `moana-u1,moana-u2,moana-u3,moana-u4,moana-u8,moana-y5,moana-y6,moana-y7` (y7도 디스크 부족)

### 2026-11-22~23 (Qwen3-VL-8B knockout)
- job 222883 (r4, 66분) 성공: 422문항 × 131변형, 기준선 차이 최대 1.5(허용치 4.0), 행동 답 불일치 0, bf16 동률 뒤집힘 6
- 분석: `analyze_knockout.py` → Mac `results/job-222883/` (knockout_summary.csv, knockout_qwen3_8b.png, knockout_7b_vs_8b.png)
- 마지막 토큰 전체 층 차단 (7B → 8B)
  - → src 객체: second_only y1 97%→20% / 95%→2%
  - → 질문 위치 객체: none 3%→100% / 3%→77%, second_only y0 0%→90% / 0%→70%
  - → 가정 문장: second_only y1 97%→87% / 95%→52% (8B는 18–25층에서만 효과, 24층 이후 0 — patching의 hyp 23층 0과 일치)
  - → 세 번째 객체: 효과 없음 (대조)
  - 이미지 차단 효과 층: 7B 21–28 / 8B 24–35
- qspan→hyp: 6–19층 차단 시 none y1 3%→20% (7B 9–17층 역효과가 8B에서도 재현), 18–25층 차단 시 second_only y1 95%→3%
- 해석: 8B도 (B) — 답은 이미지 src에서 읽고, 실패는 y0 경로와의 경쟁. 8B는 y0을 끊어도 77%(100% 아님) → y0 신호가 다른 경로로도 들어옴, lens의 "틀릴 때 y0 강한 확신"과 일치
- 분석 문서(claude.ai artifact 4iWmP38DPrDUCq9ogYyfLK) 4장에 반영

### 2026-11-18 (팀원 실험 공유)
- 팀원: 가정 문장 끝 "." 토큰 hidden state 분석 (질문은 넣지 않음. causal 구조라 질문 유무와 무관하게 같은 값)
  - 층별 linear probe 6개: 실제 장면 왼/가운데/오른쪽, 가정 장면 왼/가운데/오른쪽 → 둘 다 잘 맞힘, 가정 장면은 층이 깊을수록 정확도 상승
  - 가정 B의 activation을 특정 층에서 가정 A에 이식 → 층에 따라 결과가 달라졌다고 함 (위치·수치 미확인)
  - 원본 대비 여러 가정(가정1, 가정2…)을 만들어, 가정2의 "." 값을 가정1에 넣었을 때 가정1 표현이 어떻게 바뀌는지 확인
- 우리 결과와의 관계: 우리 probing `hyp_end`(같은 위치)에서도 교환 후 색 L16–22 75–80%. 깊이에 따라 오른다는 점은 단순 선형 조합보다 실제 계산 쪽을 시사 → "가정 장면을 '.'에서 만들고(중간 층) 질문 토큰으로 넘기지만(15–19층), 답 색은 원본 이미지에서 다시 읽음(21층~)"이라는 혼합 구조 가능성. RQ1 결론 문구 재검토 필요

### 2026-11-18 (Qwen3-VL-8B 재현)
- lens 220859 실패: 마지막 층 lens vs 실제 logits diff 0.0625 > 허용치 0.01 (Qwen3는 logit 크기가 커서 bf16 반올림 오차 큼) → `logit_lens.py` 허용치 0.5로 완화. knockout 220867 / patching 220868은 lens 결과 없어서 연쇄 실패
- lens 220869 (moana-r4, 6분) 성공: 3,600문항, max_final_lens_diff 0.125, behavior argmax 불일치 0
- patching 220871 (r4, 42분) 성공: 300쌍, 36층. transfer 중앙값
  - 가정 문장: 0–15층 ≈1.0 → 16–22층 감소 → 23층부터 0
  - 질문 구간: 0–15층 ≈0 → 16–22층 상승(21층 0.80) → 23층부터 1.0
  - 마지막 토큰: 0–19층 0 → 22층 0.43, 23층 0.67, 30층 0.89, 35층 1.0
  - → 7B와 같은 경로(가정 문장 → 질문 토큰 → 마지막 토큰). 전환 층 상대 깊이도 비슷(약 45–60%). 마지막 토큰 단계는 7B보다 늦고 완만
  - 해석: 8B가 H를 덜 맞히는(19% vs 42%) 이유는 경로 부재가 아니라 마지막 경쟁에서 y0가 더 자주 이기는 것일 가능성 → 8B knockout으로 확인
- knockout 220870 실패: hook 경로 기준선 vs 일반 forward color logit diff 1.25 > 1.0 → `attn_knockout.py` 허용치 4.0으로 완화 (효과는 같은 hook 경로 기준선 대비라 영향 없음). 8B는 H_full 장면 2개뿐 → none / second_only 위주 분석
- 재제출 명령: Mac `./sync_seraph.sh push` → 셰라프 `sbatch --exclude=moana-u1,moana-u2,moana-u3,moana-u4,moana-u8,moana-y6 scripts/mi/knockout_qwen3.sbatch full 220869`
- 팀미팅 브리프 Doc 작성(결과 요약 + 부록 Q&A: 실험별 의미, "정답 경로 차단은 당연하지 않나" 반론 대응 표)

### 2026-11-18 (activation patching)
- `scripts/mi/act_patching.py` + `patching_qwen25.sbatch`, job 220724 (moana-r4, 46분). 220722(y6)는 exit 127(conda 미설정 추정), 220723(y5)는 디스크 부족
  - 같은 장면·같은 질문 위치에서 교환 쌍만 다른 H 프롬프트 3개 → src가 left/middle/right로 모두 다름. 순서쌍 300개 (X ← Y)
  - Y의 층 l 출력 residual을 X의 같은 토큰에 덮어씀: 가정 문장 / 질문 구간(마지막 포함) / 마지막 토큰, 28층 각각
  - transfer = (Δ_patched − Δ_X)/(Δ_Y − Δ_X), Δ = logit(c_Y) − logit(c_X). 0 = 효과 없음, 1 = Y의 답으로 전환
  - 결과: 서버 `results/hyposcene/job-220724/`, Mac `results/job-220724/` (`patching_summary.csv`, `patching_qwen25_7b.png`)
- 결과 (transfer 중앙값)
  - 가정 문장 토큰: 0–14층 ≈1.0 → 15–19층 감소 → **20층부터 0**
  - 질문 구간: 0–14층 ≈0 → 15–19층 상승 → **20층부터 1.0**
  - 마지막 토큰: 0–17층 0 → 18–21층 상승(21층 0.79) → 26층부터 1.0 (sanity: 27층 = 1.0)
- 해석: 교환 정보는 **15–19층에서 가정 문장 → 질문 토큰으로 이동**하고, 20층 이후에는 가정 문장이 더 이상 필요 없음. 마지막 토큰은 19–26층에 걸쳐 질문 토큰에서 받아옴
  - knockout과 합치면: 질문 토큰이 15–19층에 "원본에서 읽을 객체" 정보를 가정 문장에서 가져오고, 마지막 토큰은 21–28층에 이미지의 그 객체 영역(src)과 질문 위치 객체(y0)에서 색을 직접 읽어 경쟁 → **가설 (B) question transformation**
  - (A) 반대 근거: 20층 이후 가정 문장 토큰은 답에 인과적 영향 없음 (patching 0, knockout last→hyp 0) — 가정 문장 쪽에 미리 만든 '바뀐 장면'에서 답을 읽지 않음
  - 주의: 20층 질문 구간이 담는 것이 '포인터'인지 '색'인지는 patching만으로 구분 안 됨. logit lens(색은 22층 이후 등장)와 knockout(21–28층 이미지 src 차단 시 붕괴)이 포인터 해석을 지지

### 2026-11-18 (attention knockout)
- `scripts/mi/attn_knockout.py` + `knockout_qwen25.sbatch`, full job 220680 (moana-r4, 1시간). 그룹당 60문항 × (H 4그룹 + V + R) = 360문항, 문항당 101 변형
  - 층 창 5층(stride 3) + 전체 층에서 query(마지막 토큰 `last` / 질문 구간 `qspan`) → key(이미지 src 객체·질문 위치 객체·세 번째 객체·이미지 전체, 가정 문장) attention 차단
  - 검증: 차단 없는 hook 경로 vs 일반 forward 색 logit 차이 ≤ 0.25 (bf16), 행동 실험 첫 토큰 불일치 0, bf16 동률 뒤집힘 4문항(효과는 같은 경로 기준선 대비라 무관)
  - 결과: 서버 `results/hyposcene/job-220680/`, Mac `results/job-220680/`, 분석 `scripts/mi/analyze_knockout.py` → `knockout_summary.csv`, `knockout_qwen25_7b.png`
- 대조군 정상: V에서 질문 구간→정답 객체 차단 시 정답률 100% → 20%. R에서 질문 위치 객체 차단 시 y0 100% → 20~45%
- **H 핵심 결과 (전체 층 차단, 마지막 토큰 기준)**
  - 마지막 토큰 → 이미지 **src 객체**(교환 후 질문 위치로 오는 객체) 차단: Δ −4~−5, full 장면 y1 정답 97% → 8% (y0으로 바뀜)
  - 마지막 토큰 → 이미지 **질문 위치 객체**(y0) 차단: Δ +5, **교환 안 한(none) 장면도 y1 3% → 100%**, second_only의 y0 답 위치 0% → 90%
  - 마지막 토큰 → 가정 문장 차단: 효과 ≈ 0 (모든 그룹). 세 번째 객체 차단: ≈ 0 (특이성 대조)
  - 효과는 21~28층 창에서만 나타남 (logit lens의 결정 층과 일치)
- 질문 구간(qspan) 차단의 층별 패턴
  - 12~20층: 질문 구간 → 질문 위치 객체 차단 시 y1 감소 (full 97% → 40%) — 질문 위치에 있는 객체가 무엇인지 읽는 단계로 보임
  - 15~23층: 질문 구간 → 가정 문장 차단 시 y1 감소 (full 97% → 25%) — 교환 정보 통합
  - 9~17층: 질문 구간 → 가정 문장 차단 시 오히려 y1 증가 (none 3% → 53%) — **해석 보류**, 추가 확인 필요
- **해석 (7B)**: 가설 (B) question transformation 지지, (A) 근거 없음
  1. 중간 층(~12–23)에서 질문 토큰이 이미지의 질문 위치 객체와 가정 문장을 읽어 "원본에서 읽을 객체(src)"를 가리킴
  2. 후반(21–28층)에 마지막 토큰이 이미지 토큰에서 **src 객체 색(y1)과 질문 위치 객체 색(y0)을 둘 다 직접 읽고 경쟁**
  3. 실패는 src를 못 찾아서가 아니라(질문 위치 객체 경로만 끊으면 거의 100% y1), **질문 위치를 문자 그대로 읽는 경로(y0)가 이겨서** 생김 — logit lens의 "두 후보 동시 상승 후 선택 실패", probing의 "실패 장면에도 정보 존재"와 일치
  - 주의: knockout은 제거 실험. 바꿔 넣기(patching)로 같은 결론이 나오는지 확인 필요

### 2026-11-17 (probing)
- `scripts/mi/probe_hidden.py` + `probe_qwen25.sbatch`, job 220466 (약 1시간 40분). 다항 로지스틱 회귀(torch LBFGS), family 단위 5-fold, 라벨 셔플 대조
- 결과: `/data/hisbulletp/results/hyposcene/job-220466/probe.csv`, Mac `results/job-220466/`, 그림 `probe_qwen25_7b.png`
- 가정 문장 끝(질문 전): 교환 쌍 위치 L8~ 99–100%, 원래 색 ~80–90%, 교환 후 색 L16–22 ~75–80% (대조 ~17%)
- 마지막 토큰: 질문 위치 L1~ 100%, 참조 원본 위치(src) L10~ ~98–100%, y0(원래 답 색) L20 100%, y1(교환 후 답 색) L20 85% → L28 96%
- 위치 단어 토큰: y0 L20 97%, y1 L20 75% — 원래 답이 더 일찍·강하게 표상됨
- 장면 패턴별(full / second_only / none) 정확도 차이 거의 없음 — 교환을 안 한 장면에서도 y1이 마지막 토큰에서 96% 디코딩
- **해석 주의**: src_pos는 (질문 위치 + 교환 쌍)의 선형 결합으로, 교환 후 색은 (언급된 두 객체 색 + 질문 위치 원래 색)의 선형 결합으로 디코딩될 수 있음 (위치 단어 L0에서 src 50% = 질문 위치만으로 1개 배제). → **probing만으로 (A)/(B) 판별 불가**. 확인된 것은 재료 정보(쌍 위치, 원래 배치, 질문 위치)가 중간 층부터 존재하고, 실패 장면에서도 정보가 빠져 있지 않다는 점 → 실패는 정보 부재가 아니라 최종 선택/읽기 단계 (logit lens와 일치)
- 다음: 인과 실험. 마지막 토큰이 답 색을 (i) 이미지의 원본 위치 영역에서 직접 읽는지(B: query-driven retrieval) vs (ii) 가정 문장 쪽 텍스트 토큰에서 읽는지(A: 미리 만든 장면) — 층별 attention knockout / activation patching

### 2026-11-17 (logit lens)
- `scripts/mi/logit_lens.py` + `logit_lens_qwen25.sbatch`: smoke 220463 (30 입력) → full 220464 (moana, 8분 34초)
  - O/V/H/R 3,600문항, 고유 입력 2,520개. 검증: 마지막 층 lens = 실제 logits (diff 0.0), 첫 토큰 불일치 0
  - 결과 `/data/hisbulletp/results/hyposcene/job-220464/` (lens.npz, items/inputs.jsonl, meta.json, hidden.npy ~5GB: 9 위치 × 29층)
  - Mac 사본(작은 파일만): `results/lens-full/`, 분석 `scripts/mi/analyze_lens.py` → `results/lens-full/analysis/` (summary.csv, decision_layer.csv, items_delta.csv, logit_lens_qwen25_7b.png)
- 결과 (변경 위치, 마지막 토큰, Δ = logit(y1) − logit(y0))
  - 색 답은 **22층 이후에만** 나타남 (28층 모델의 마지막 1/4). 0~21층 Δ ≈ 0
  - V/R: 22~24층에서 결정 (24층에서 V 100% Δ>0, R 100% Δ<0), 최종 |Δ| 9~12
  - H: 결정 층은 V/R과 비슷(23~24층)하지만 **마진이 작음** (최종 |Δ| 2~3). 24~27층 Δ>0 비율 ~0.7 → 마지막 28층에서 ~30% 문항의 방향이 정해짐
  - 정답 H에서 "y0이 먼저 오르고 나중에 y1로 바뀌는" 단계는 **보이지 않음** — 처음부터 y1 쪽으로 감
  - H에서는 24층에서 **y0·y1(교환 대상 두 색)이 함께 상위로** 올라오고(중앙 순위 수십~수백), 교환과 무관한 세 번째 색은 ~2,500위. V/R은 정답 색만 올라옴 (오답 색 ~6,000위)
  - 같은 second_only 장면 안에서 y1을 답한 위치와 y0을 답한 위치는 22층까지 구분 안 되고 23층부터 갈라짐
- 해석 (관찰 수준, 인과 아님): 가정 교환 처리는 늦은 층에서 "교환 대상 두 색 후보를 모두 꺼낸 뒤 고르는" 형태로 보임. 실패는 후보를 못 꺼내서가 아니라 고르는 단계에서 일어남 → probing/patching은 22~28층, 마지막 토큰·위치 단어·가정 문장 끝에 집중

### 2026-11-17
- Qwen2.5-VL-7B smoke 220277 (moana-y2, 3분 25초) 정상, pilot 220358 (moana-r4, 27분 45초) COMPLETED
  - run `qwen25-new-pilot-6cc66aa15c`, eval `ev-898dfc6b0f`, manifest `mf-61a7ca72df42` (Qwen3·원 작업자와 동일)
  - 결과: `batch_results/pilot-220358.tgz` → `results/pilot-220358/` 해제, `analyze_pilot-220358.txt`
  - step0_processed_equals_raw 7200/7200 True, 실행·파싱 오류 0
- **원 작업자 Qwen2.5 결과 재현됨**: H 변경 위치 42.1% [40.0, 44.3] (원 42.5%), R 99.7%, K 교환 71.0% (원 70.6%), H 비변경 84.7% (원 84.4%)

| 지표 (pilot, 720 변경 위치) | Qwen2.5-VL-7B (220358) | Qwen3-VL-8B (148096) |
|---|---|---|
| H 변경 위치 | 42.1% | 18.9% |
| H 원래 답 고수 | 57.9% | 81.1% |
| H 비변경 위치 | 84.7% | 99.4% |
| K 교환 객체 | 71.0% | 99.6% |
| 질문 위치 left / middle / right | 60.8 / 17.1 / 48.3% | 54.2 / 2.1 / 0.4% |
| 교환 거리 adjacent / far | 34.2 / 57.9% | 6.7 / 43.3% |
| 도착 객체 first / second-mentioned | 18.3 / 65.8% | 20.0 / 17.8% |

- 장면 단위 세 위치 패턴 (360)

| 패턴 | Qwen2.5-VL-7B | Qwen3-VL-8B |
|---|---|---|
| full (교환 완전 적용, 비변경 오답 포함) | 37 (10.3%) | 1 (0.3%) |
| second_only (나중 언급 객체만 이동) | 200 (55.6%) | 63 (17.5%) |
| first_only | 29 (8.1%) | 71 (19.7%) |
| none (교환 미적용) | 94 (26.1%) | 225 (62.5%) |

- 관찰
  - 두 모델 모두 middle 질문이 가장 약하고, 양 끝(far) 교환이 인접 교환보다 쉬움
  - Qwen2.5는 "나중에 언급된 객체만 옮긴" 패턴이 지배적 → 오답이 무작위가 아니라 체계적
  - Qwen2.5 K 오답 209개 전부 교환 상대의 색 → 위치 교환을 색(속성) 교환처럼 처리하는 경우가 있음 (binding 혼동 가능성)
  - Qwen2.5 비변경 위치 오답 55개 중 45개가 나중 언급 객체의 색
- MI 대조쌍 선정 기준: Qwen2.5에서 장면 단위 full(37) vs none(94) vs second_only(200). 문항 단위 정답 여부로 고르지 않음

### 2026-11-16
- `qwen2_5_vl.py` 170행에 `use_model_defaults=False` 추가 (원본 `.bak`)
- Job 220266 (moana-y2, 2분 27초): Qwen2.5-VL-7B 다운로드 완료 (16G, `/data/hisbulletp/models/Qwen2.5-VL-7B-Instruct`, `.REVISION` 기록)
- Qwen3 pilot 148096 `analyze_run.py` → `results/pilot-148096/analyze_qwen3_148096.txt`
  - H 변경 위치 정확도 — 질문 위치별: left 54.2% / middle 2.1% / right 0.4%
  - 교환 거리별: adjacent 6.7% / far(left↔right) 43.3%
  - (장면, 연산) 단위 세 위치 패턴 (360): none 61.9%, first_only 19.7%, second_only 17.5%, **full 0.3% (1개)**
  - → Qwen3의 H 정답 136개는 교환을 일관되게 적용한 결과가 아님. 한쪽 객체만 옮긴 것과 같은 답 패턴이 대부분. MI 대조쌍을 "문항 정답" 기준으로 고르면 안 되고, 장면 단위 패턴(full vs none)으로 골라야 함
  - K 교환 객체 오답 3개는 모두 교환 상대의 색

### 2026-11-11
- 셰라프 `hyposcene` 인수인계 자료 검토 → [`seraph_handoff_summary.md`](seraph_handoff_summary.md)
- 제안서 vs `hyposcene` 비교: O/V/H/R 문항 수는 동일(360/1080/1080/1080), `hyposcene`은 B/K/H_text/R_text 추가로 7,200문항 + split + 프롬프트 고정
- 팀원: Qwen2.5-VL-32B는 가정 swap을 다 맞춘다고 공유 → 규모 대비(7B 실패 / 32B 성공)가 연구 축이 될 가능성
- 역할 분담 및 logit lens 계획 수립 → [`plan_logit_lens.md`](plan_logit_lens.md)
- GitHub 레포 `binschocolate/NLP-project` 생성, 스캐폴드 추가 (커밋 전)

### 2026-10-16 ~ 10-17 (이전 Codex 세션, 셰라프)
- Qwen3-VL-8B smoke 148092 실패(생성 설정) → `use_model_defaults=False` 수정 → 148093 성공
- pilot 148095 로컬 디스크 부족 중단 → 148096 (moana-y3) COMPLETED, 22분 25초

| 지표 (discovery pilot, 20 family / 7,200문항) | Qwen3-VL-8B (148096) | Qwen2.5-VL-7B (원 작업자 보고서) |
|---|---|---|
| O / V / B | 100% | 100% |
| H 변경 위치 | **18.9%** (136/720) | 42.5% (306/720) |
| H 원래 답 고수 (y0) | **81.1%** | 57.5% |
| H 비변경 위치 | 99.4% | 84.4% |
| R 변경 위치 | 100% | 99.9% |
| K 교환 객체 | 99.6% | 70.6% |
| H_text / R_text | 15% (항상 "blue") | 15% |

- H 오답은 전부 y0 (다른 색 0건)

### 2026-10-29
- 중간 제안 발표. Fixed subset(18문항) behavior 결과

| 평가 | Qwen2.5-VL-7B | Qwen3-VL-8B | Gemma-3-4B |
|---|---|---|---|
| O | 100% (18/18) | 100% (18/18) | 77.8% (14/18) |
| H | 52.8% (19/36) | 19.4% (7/36) | 13.9% (5/36) |
| R | 100% (36/36) | 100% (36/36) | 94.4% (34/36) |
