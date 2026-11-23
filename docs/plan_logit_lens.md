# 실험 계획: Activation 캐싱 + Logit Lens (Qwen2.5-VL-7B)

담당: 현빈 · 작성: 2026-11-11 · 마감 기준: 최종 발표(15주차, 12월 초)

## 목표
H 정답/오답 문항에서 마지막 토큰의 층별 y0(원래 답) vs y1(교환 후 답) logit이 어떻게 갈리는지 본다.
RQ1의 첫 근거이자, 팀원의 RQ1 patching 실험이 볼 층·토큰 위치를 좁혀준다.

### 답할 질문
1. 정답 H에서 y1이 y0을 역전하는 층은? y0이 먼저 올라왔다 꺾이는지(원본 읽기 → 변환), 처음부터 y1인지
2. 오답 H에서 y1이 아예 안 오르는지(계산 실패), 오르다 y0에 밀리는지(계산 후 덮임)
3. V(실제 교환 이미지) 대비 H의 답이 몇 층 늦게 확정되는지 → 추가 계산 단계 여부
4. R에서 y1이 잠깐 올라오는지 → RQ2 간섭

### 구조적 전제
decoder-only VLM에서 이미지 토큰은 텍스트보다 앞 → causal mask상 이미지 토큰은 swap 지시를 못 봄.
"바뀐 장면 표현"이 있다면 텍스트 토큰(지시문 끝 / 질문 / 마지막 토큰)에 있어야 함.

| | (A) Modified-scene representation | (B) Question transformation |
|---|---|---|
| 계산 시점 | 질문 전, 지시문 끝에서 바뀐 배치 구성 | 위치 단어 후, 마지막 토큰에서 "참조할 원본 위치" 계산 |
| probing 예측 | 지시문 끝 토큰에서 모든 위치의 교환 후 색 디코딩 | 마지막 토큰에서 참조 원본 위치 디코딩 |

## 단계

### Step 0. 준비 (11/11~11/13)
- [x] 셰라프 `pilot-148096.tgz` 존재 확인, `results/pilot-148096` 해제 확인 (11/16)
- [ ] `src/configs`를 Mac/레포로 가져오기
- [x] 기존 Qwen3 결과에 `analyze_run.py` (11/16)
- [x] Qwen2.5-VL-7B 다운로드 (11/16, job 220266)
- [x] Qwen2.5-VL-7B behavior pilot 재실행 (11/17, job 220358) → 42.1%로 재현
- [x] MI 대조쌍: 장면 단위 full(37) / none(94) / second_only(200) 기준 (analyze_lens.py)

### Step 1. Activation 캐싱 (11/13~11/17) — ✅ 11/17 job 220464
- `hyposcene` manifest를 그대로 읽어 같은 입력·템플릿·processor 사용
- `output_hidden_states=True` forward 1회 (28층 × 3584)
- 저장 토큰 위치: 마지막 토큰, 위치 단어, 가정 문장 끝, shape_a/shape_b 언급, 이미지 토큰의 도형 영역별 평균
- 범위: O/V/H/R × 변경 위치 위주 ~2,500문항, fp16 ~3~4GB → `/local_datasets`에 저장 후 tar로 `/data/hisbulletp/results/hyposcene/job-<jobid>/`에 보관
- 검증: (1) 마지막 층 logit lens = 실제 첫 토큰 logit, (2) greedy 답 = `predictions.jsonl`

### Step 2. Logit lens (11/17~11/21) — ✅ 11/17, 결과는 progress.md 11/17 로그
- 마지막 토큰 residual → 최종 RMSNorm → lm_head, 층별 Δ = logit(y1) − logit(y0), y0/y1 순위
- 6개 색 첫 토큰 중복 여부 먼저 확인
- 그룹: H 정답 / H 오답 / V / R / O, 보조 축: swap 쌍, 질문 위치, swap 거리
- 산출물: `results/logit_lens_qwen25_7b.csv`, 층별 Δ 곡선 그림 1~2장
- 초기 층은 logit lens 신뢰도 낮음 → 중간층 이후 위주로 해석

### Step 3. RQ1 연결 (11/21~11/28) — probing ✅ 11/17 (job 220466), A/B는 인과 실험으로 판별 필요
- 캐시된 activation으로 linear probing: "참조할 원본 위치" vs "교환 후 위치별 색" → (A)/(B) 1차 판별
- Δ가 바뀌는 층·토큰을 팀원 patching 대상으로 전달
- Qwen2.5-VL-32B로 이식 (GPU 3~4장, `device_map`)

### Step 4. 정리 (12월 초)
- 발표·ICLR 보고서용 그림/표

## RQ1 causal 실험 아이디어 (팀원 설계 참고용)
대조쌍은 같은 이미지·최소 차이, 지표 logit(y1) − logit(y0)
1. Probing: 층 × 토큰 위치별로 교환 후 색 / 참조 원본 위치 / 정답 색
2. Swap 쌍 patching: swap 쌍만 다른 두 입력 간 층·토큰별 activation 교체 → 교환 정보 위치
3. 위치 단어 patching: 질문 위치만 다른 입력 → 질문 정보 경로
4. Interchange intervention: "참조 원본 위치" 방향만 교체 → 답이 바뀌면 (B)의 인과 증거
5. 정답/오답 대비: 7B 정답 문항 activation을 오답 문항에 넣어 고쳐지는지, 32B vs 7B patching 맵 비교
- H ↔ R 대조쌍 patching을 추가하면 RQ2(참조 장면 선택)도 같은 파이프라인으로 분석

## 32B 관련 주의
- bf16 ~64GB → RTX 3090 3~4장 필요 (계정 GPU 한도 16장, y 노드 1대 = 4장)
- 4bit 양자화는 내부 분석 신뢰도 문제로 비추천
- 팀원의 "다 맞춘다"는 `hyposcene` pilot 프로토콜·H 변경 위치 720 기준으로 재확인 필요

## Slurm
- 개발: `srun -p debug_ce_ugrad` (최대 4시간)로 10~20문항
- 전체: `sbatch -p batch_ce_ugrad`, 기존 `hyposcene_new.sbatch` 구조(노드 로컬 복사 → 실행 → tgz 보관) 재사용
- 7B 모델 ~16GB + 캐시 용량을 디스크 사전 검사에 반영
