# How Do VLMs Process Hypothetical Changes to Visual Scenes?

자연언어학습 (AI300300, 박준형 교수) 2026 가을 텀프로젝트 — Team 5

이미지는 원본 그대로 두고 **변화를 언어로만** 줬을 때("도넛과 커피 위치를 바꿨다고 상상해봐. 왼쪽엔 뭐가 있어?"),
VLM이 내부에서 이를 어떻게 계산하는지 Mechanistic Interpretability로 분석한다.

- **RQ1** Computation of Hypothetical Changes — modified-scene representation vs. question transformation
- **RQ2** Selection of the Reference Scene — 관측(원본) vs 가설 정보 선택
- **RQ3** Effects of Hypothetical Complexity — single / sequential / swap-and-reverse

**처음 보는 사람은 [`docs/HANDOFF.md`](docs/HANDOFF.md)부터.**
새 AI 세션은 [`docs/AI_ONBOARDING.md`](docs/AI_ONBOARDING.md)부터 (붙여넣을 시작 프롬프트 포함). 개념·그림 해설은 [`docs/concepts_and_figures.md`](docs/concepts_and_figures.md).

자세한 연구 개요: [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) · 진행 로그: [`docs/progress.md`](docs/progress.md)

---

## Repository Structure

> 현재 실험은 셰라프 `hyposcene` 환경에서 `scripts/mi/` 코드로 돌린다 (실행법: [`docs/HANDOFF.md`](docs/HANDOFF.md) 6장). 아래 `src/`·`vlmhyp` 환경 안내는 초기 뼈대로, 지금 실험에는 쓰지 않는다.

```
.
├── configs/            # 실험 설정 (yaml)
├── docs/               # 연구 개요, 진행 로그
├── scripts/            # Seraph(Slurm) 실행 스크립트, 환경 설정
├── src/
│   ├── data/           # synthetic scene + QA 생성
│   ├── eval/           # behavior 평가 (O / V / H / R)
│   └── analysis/       # probing, activation patching, ablation
├── results/            # 작은 결과물만 커밋 (csv, json, figure)
├── logs/               # slurm 로그 (커밋 안 함)
├── notebooks/          # 탐색용 노트북
└── paper/              # ICLR LaTeX 최종 보고서
```

---

## Seraph GPU 서버 사용 (moana)

> master 노드에서는 **git clone/pull과 srun/sbatch 제출만**. python 실행, AI 에이전트, 재귀 탐색 금지.

### 1. Clone (master 노드)
```bash
cd /data/$USER
git clone https://github.com/binschocolate/NLP-project.git
cd NLP-project
```
private 레포라 GitHub PAT 또는 SSH key가 필요하다.

### 2. 환경 설치 (GPU 노드에서 1회)
```bash
bash scripts/srun_debug.sh            # GPU 노드 대화형 세션 (-w 노드 지정: bash scripts/srun_debug.sh moana-y4)
bash scripts/setup_env.sh             # conda env 생성 + torch/requirements 설치
```
PyTorch는 GPU를 할당받은 상태에서 설치해야 GPU 버전이 깔린다.

### 3. 실행
```bash
# 디버깅 / 짧은 실행 (srun 세션 안에서)
source scripts/env.sh
conda activate vlmhyp
python -m src.data.generate_scenes --config configs/default.yaml

# 긴 실행 (master에서 env activate 후 제출)
conda activate vlmhyp
sbatch scripts/sbatch_template.sh
```

### 저장 위치 규칙
| 무엇 | 어디 | git |
|---|---|---|
| 코드, config | `/data/$USER/NLP-project` (NAS) | ✅ |
| 생성 이미지, QA, activation 캐시 | `/local_datasets/$USER/vlm-hyp/` (GPU 노드 로컬) | ❌ |
| HF 모델 캐시 | `$HF_HOME` (`scripts/env.sh`에서 설정) | ❌ |
| 요약 결과 (csv/json/figure) | `results/` | ✅ |

- NAS에 생성 이미지를 직접 쓰거나 dataloader 경로로 지정하지 않는다.
- 보관이 필요한 대용량 결과는 tar 한 파일로 묶어서 NAS로 옮긴다.
- `/local_datasets`는 노드마다 따로라, 다른 노드에서 돌리면 데이터를 다시 생성한다 (synthetic이라 몇 초).

---

## Experiment Log 규칙
결과를 `docs/progress.md`에 기록할 때 **날짜 · commit hash · config · 노드**를 같이 적는다.
```bash
git rev-parse --short HEAD
```
