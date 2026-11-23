# NLP 텀프로젝트 — How Do VLMs Process Hypothetical Changes to Visual Scenes?

- **수업:** 자연언어학습 (AI300300, 박준형 교수), 경희대 2026 가을
- **팀:** Team 5 (AugMented Intelligence Lab, amilab.khu.ac.kr)
- **최종 업데이트:** 2026-11-10

---

## 1. 수업 요구사항

### 텀프로젝트
- 언어모델 관련 연구 주제를 제안하고 한 학기 동안 수행
- 발표 2회: 중간 제안 발표(midterm 직후) + 최종 발표
- 최종 보고서: **LaTeX, ICLR 포맷, 영어**
- AI에 글쓰기를 과도하게 의존하지 말 것 — 교수님은 **storyline**을 봄

### 제안 발표 기대사항 (완료)
- 15분 발표, research-oriented 또는 project-based
- 스스로 문제 정의 → 기존 문헌 내 위치 설정 + 문제가 **실재한다는 근거**
- 문제에 맞춘 방법론 제안
- 구체적 실험 계획 (가능하면 baseline 실행): 사용 모델, 평가 방법

---

## 2. 연구 개요

### 분야
VLM의 **Mechanistic Interpretability(MI)** — 정답 여부가 아니라 모델 내부에서 *어떻게* 계산하는지를 역공학.
- Internal representations: 내부에 어떤 정보가 인코딩되는가
- Computational mechanisms: 컴포넌트가 그 정보를 어떻게 사용하는가
- Causal interventions: 개입 시 출력이 예측대로 바뀌는가
- 참고 예시: IOI circuit in GPT-2 small (Wang et al., 2022) — activation patching으로 head 단위 기여 분석

### 문제 설정
- VLM은 원본/실제 swap된 이미지 각각에 대한 공간 질문("왼쪽에 뭐가 있어?")은 잘 맞힘
- **이미지는 원본 그대로, 변화는 언어로만** 주면?
  > "Imagine swapping the positions of the donut and the coffee cup, while keeping each object's appearance unchanged. After the imagined swap, what is on the left?"
- 이 가설적 변화를 VLM이 내부에서 어떻게 처리하는가?

### Research Questions
| RQ | 질문 | 세부 |
|---|---|---|
| **RQ1** Computation of Hypothetical Changes | 가설적 장면에 대한 답을 어떻게 계산하나? 맞은/틀린 경우 차이는? | (1) Modified-scene representation: 바뀐 장면 표현을 내부에 구성<br>(2) Question transformation: "swap 후 왼쪽" → "원본의 오른쪽"으로 질문 변환 후 원본에서 retrieval |
| **RQ2** Selection of the Reference Scene | 질문에 따라 관측(원본) vs 가설 정보를 어떻게 선택하나? | 동일 swap 지시 + "swap 후" 질문 vs "원본(swap 전)" 질문 |
| **RQ3** Effects of Hypothetical Complexity | 변환이 복잡해질수록 내부 계산은 어떻게 달라지나? | Single swap / Sequential swap / Swap-and-reverse |

---

## 3. Related Works & Positioning

| 논문 | 핵심 | 우리와의 차이 |
|---|---|---|
| Cui et al., *The Dual Mechanisms of Spatial Variable Binding in VLMs* (arXiv:2603.22278, 2026) | Spatial binding은 주로 vision-derived ordering 신호, LM backbone은 보조 메커니즘 | 데이터셋 셋업 참고 |
| Kang et al., *Linear Mechanisms for Spatiotemporal Reasoning in VLMs* (ICLR 2026) | 객체 위치가 spatial ID로 텍스트 activation에 선형 binding, 개입 시 공간 판단 변화 | 변화가 **언어로만** 주어질 때 이 표현이 어떻게 쓰이는가 |
| Tang et al., *Do Language Models Track Entities Across State Changes?* (ICML 2026) | LM은 상태를 점진 갱신하기보다 query 이후 최종 위치에서 정보를 집계 | VLM이 수정된 장면을 표현하는가, query-driven retrieval인가 (RQ1) |

---

## 4. 실험 셋업

### 데이터셋 (Controlled Scenes)
- Cui et al. (2026)와 유사한 synthetic scene으로 시작 → 이후 COCO 자연 이미지로 확장
- 도형 3개를 Left / Middle / Right에 배치, 공간 순열 3! = 6
- Fixed-Color Subset: 1개 고정 조합 (예: red square, green circle, blue triangle)
- Full Pilot: 20개 shape-color 조합

| 조건 | 질문 유형 | Fixed-Color Subset | Full Pilot |
|---|---|---|---|
| O | 원본 이미지의 각 위치 색 | 18 | 360 |
| V | 실제 swap된 이미지의 각 위치 색 | 54 | 1,080 |
| H | 상상한 swap 후 각 위치 색 | 54 | 1,080 |
| R | 가설 지시가 있어도 원본 위치 색 | 54 | 1,080 |
| **Total** | | **180** | **3,600** |

### Behavior Evaluation (Fixed Subset, 완료)
| 평가 | Qwen2.5-VL-7B | Qwen3-VL-8B | Gemma-3-4B |
|---|---|---|---|
| O: Original position | 100% (18/18) | 100% (18/18) | 77.8% (14/18) |
| H: Post-swap position | **52.8% (19/36)** | 19.4% (7/36) | 13.9% (5/36) |
| H — Left | 75.0% (9/12) | 58.3% (7/12) | 0% (0/12) |
| H — Center | 25.0% (3/12) | 0% (0/12) | 16.7% (2/12) |
| H — Right | 58.3% (7/12) | 0% (0/12) | 25.0% (3/12) |
| R: Original position after instruction | 100% (36/36) | 100% (36/36) | 94.4% (34/36) |

**관찰**
- O·R은 거의 완벽, H에서 급락 → 문제가 실재함
- H — Center가 전반적으로 특히 약함

### 분석 모델
- **Qwen2.5-VL-7B 고정** + controlled setup으로 초기 mechanistic 분석
- 이유: baseline localization 완벽 + H에서 정답/오답이 섞여 있어 내부 계산 비교 분석에 적합

---

## 5. 진행 상황

| 단계 | 상태 |
|---|---|
| 주제 선정 / RQ 정의 | ✅ 완료 |
| Related work 조사 | ✅ 완료 |
| Synthetic 데이터셋 설계 | ✅ 완료 |
| Fixed subset behavior baseline (3개 모델) | ✅ 완료 |
| 중간 제안 발표 (2026-10-29) | ✅ 완료 |
| Full pilot (3,600 QA) behavior 평가 | ⬜ 예정 |
| RQ1~3 mechanistic 분석 (probing, activation patching, ablation 등) | ⬜ 예정 |
| COCO 자연 이미지 확장 | ⬜ 예정 |
| 최종 발표 (15주차, 12월) | ⬜ 예정 |
| 최종 보고서 (LaTeX, ICLR) | ⬜ 예정 |

---

## 6. 본 실험 전 확인/보완 사항

- [ ] **H 문항 수 불일치:** 데이터셋 표는 54, 평가 표 분모는 36. swap 영향 위치만 평가한 것으로 보이나 기준 명시 필요
- [ ] **V 조건 결과 미보고:** 실제 swap 이미지 정확도(대조군) 확인 필요
- [ ] **표본 크기:** fixed subset은 12~36문항 → full pilot으로 behavior 결과 재산출
- [ ] **RQ1 판별 실험 설계:** (1) modified-scene representation vs (2) question transformation 구분
  - 어느 token 위치(객체 token / swap 지시 token / 마지막 token)에서 swap 후 위치 정보가 probing되는지
  - Activation patching 시 답이 어떻게 뒤집히는지

---

## References
1. Wang et al., *Interpretability in the Wild: A Circuit for Indirect Object Identification in GPT-2 Small*, arXiv:2211.00593, 2022
2. Radford et al., *Language Models are Unsupervised Multitask Learners*, OpenAI Blog, 2019
3. Lin et al., *Microsoft COCO: Common Objects in Context*, ECCV 2014
4. Cui et al., *The Dual Mechanisms of Spatial Variable Binding in Vision-Language Models*, arXiv:2603.22278, 2026
5. Kang et al., *Linear Mechanisms for Spatiotemporal Reasoning in Vision Language Models*, ICLR 2026
6. Tang et al., *Do Language Models Track Entities Across State Changes?*, ICML 2026
7. Bai et al., *Qwen2.5-VL Technical Report*, arXiv:2502.13923, 2025
8. Bai et al., *Qwen3-VL Technical Report*, arXiv:2511.21631, 2025
9. Gemma Team, *Gemma 3 Technical Report*, arXiv:2503.19786, 2025
