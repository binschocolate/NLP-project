# src/analysis

Qwen2.5-VL-7B 대상 mechanistic 분석.

| 분석 | 목적 |
|---|---|
| Linear probing | token 위치(객체 / swap 지시 / 마지막 token) × layer별로 swap 후 위치 정보가 디코딩되는지 → RQ1 (1) vs (2) |
| Activation patching | H ↔ V / H ↔ R 간 activation 교체 시 답 변화 → 인과적 컴포넌트 |
| Ablation | 후보 head/layer 제거 시 H 정확도 변화 |

activation 캐시는 `${LOCAL_ROOT}/outputs/activations/`에 저장 (git 제외).
