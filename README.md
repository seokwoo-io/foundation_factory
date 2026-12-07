# model_factory

**모델 서빙 인프라.** 여러 Foundation Model을 항상 띄워 두는 서빙 시스템이 아니라,
API 요청이 오면 해당 모델을 샌드박스(Docker 또는 venv 프로세스)에 올려 추론하고 끝나면 GPU를 회수하는
공통 실행 인프라입니다. 패키지·CLI 이름은 `fm_serve` / `fm-serve`를 그대로 씁니다
(`/home/projects/fm_serve`는 이 디렉터리를 가리키는 심볼릭 링크입니다).

운영: `deploy/`의 supervisord 설정으로 API 서버를 상시 기동합니다 → [운영](#운영).

```
Agent ──HTTP──▶ API ──▶ Runtime (lifecycle) ──▶ Sandbox backend ──▶ Worker (모델 1개 + Adapter)
                           │        ▲                docker | process
                           ▼        │
                       Scheduler  Registry ◀── models/manifests/*.yaml
                       (GPU 배치)  WeightStore ◀── Hugging Face / URL / S3 / NAS
```

## 설계 원칙과 구현 위치

| 원칙 | 구현 |
|---|---|
| Runtime과 Scheduler 분리 | `scheduler/`는 배치와 eviction을 **결정**만 하고(예약 장부 보유), `runtime/`이 프로세스 시작·종료를 **실행**합니다. |
| Model Lifecycle 관리 | 요청 시 로드 → 추론 → idle TTL, `keep_alive_s=0`, 명시적 unload, 또는 다른 모델을 위한 eviction으로 종료. 종료가 끝난 뒤에만 GPU 예약을 해제합니다. |
| Manifest 기반 등록 | `models/manifests/<id>.yaml` + adapter 디렉터리만 추가하면 됩니다. `src/`는 수정하지 않습니다. |
| Adapter로 모델별 차이 흡수 | 모든 모델이 `preprocess → infer → postprocess` 계약(`adaptors/base.py`)과 같은 요청/응답 형식을 따릅니다. |
| Docker Sandbox 우선 | `backend: auto`는 Docker가 있으면 Docker, 없으면 모델별 venv 프로세스를 씁니다. 새 백엔드는 `SandboxBackend` 구현 하나입니다. |
| 가중치는 저장소 밖 | manifest가 출처를 선언하고 `weights_dir`(기본 `~/.cache/fm_serve/weights`)로 받습니다. `models/`에는 가중치를 두지 않습니다. |

## 디렉터리

```
models/
  manifests/<id>.yaml          모델 선언 (식별자, 실행 환경, GPU 요구량, 가중치 출처, 입출력)
  adaptors/<id>/               adapter.py, preprocessing.py, postprocessing.py, requirements.txt, Dockerfile
  custom/<id>/                 사이트 전용 모델 (manifest.yaml 포함). echo/ 가 최소 예제
  README.md                    모델 추가 방법
configs/
  runtime/default.yaml         백엔드, 디렉터리, idle TTL, 포트
  gpu/default.yaml             스케줄러 정책 (best_fit, eviction, headroom)
  models/<id>.yaml             (선택) manifest에 덮어쓰는 배포별 설정
src/fm_serve/
  manifest.py registry.py      스키마와 레지스트리
  weights.py                   가중치 스토어 (huggingface | url | s3 | local)
  scheduler/                   GPU 인벤토리와 배치 결정
  runtime/                     모델 라이프사이클
  sandbox/                     실행 백엔드 (docker, process)
  worker/                      샌드박스 안에서 도는 HTTP 워커 (표준 라이브러리만 사용)
  adaptors/                    Adapter 공통 계약과 I/O 헬퍼
  api/ cli.py                  Agent용 HTTP API, CLI
tests/                         스케줄러·라이프사이클·레지스트리 테스트 (실제 워커 프로세스, 가짜 GPU)
```

## 모델

| 분류 | id | task | 가중치 출처 | 비고 |
|---|---|---|---|---|
| 유전자 섭동 | `gears` | `predict_perturbation` | Harvard Dataverse (공식) | Norman 2019, K562 CRISPRa. 단일·2중 유전자, 5,054 유전자 출력 |
| | `state` | `embed`, `predict_perturbation` | HF `arcinstitute/SE-600M`, `ST-SE-Replogle`, `ST-HVG-Replogle` | `se-600m` 임베딩 → `st-se-replogle-k562` 예측 체인. 비상업 라이선스 |
| | `txpert` | `predict_perturbation`, `list_perturbations` | Zenodo 15420279, 코드는 GitHub 고정 커밋 | K562 CRISPRi, GAT / Exphormer 3종. 비상업 라이선스 |
| 세포 표현 | `tahoe-x1` | `embed` | HF `tahoebio/Tahoe-x1` | 70m / 1b / 3b (512 / 2048 / 2560차원) |
| | `geneformer` | `embed` | HF `ctheodoris/Geneformer` | V2-104M / V2-316M / CLcancer / V1-10M |
| 약물 반응 | `cpa` | `predict_perturbation`, `list_perturbations`, `embed` | **공개 체크포인트 없음** → `source: local` | Combo Sci-Plex (A549). `models/adaptors/cpa/train_combosciplex.py`로 학습(H100 약 48분) |
| | `chemcpa` | `predict_perturbation`, `list_perturbations` | Backblaze B2 (저자 공개) + Google Drive | sci-Plex 187개 약물 × 3 세포주, 임의 SMILES 지원 |
| 병리 (TCGA) | `h-optimus-0` | `embed` | HF `bioptimus/H-optimus-0` | **gated**: HF_TOKEN 필요. 224×224 타일 → 1536차원 |
| | `hibou` | `embed` | HF `histai/hibou-L`, `hibou-b` | **gated**: HF_TOKEN 필요. 1024 / 768차원 |
| 단백질 서열 | `esm2` | `embed` | HF `facebook/esm2_t33_650M_UR50D` 외 | 150m / 650m / 3b (640 / 1280 / 2560차원). 서열별 평균 풀링 + 선택적 residue별 임베딩. 1022 residue 초과는 `truncate` 필요 |
| 구조·결합 | `boltz2` | `predict_structure`, `predict_affinity` | HF `boltz-community/boltz-2` | 단백질·핵산·리간드 복합체 구조(mmCIF) + 단백질–리간드 affinity. 기본 `msa_mode=empty`(서열이 외부로 나가지 않음, 정확도 저하). `server`는 ColabFold API 호출 |
| ADMET | `admet-ai` | `predict_admet`, `list_endpoints` | pip 패키지에 포함 | TDC 41개 endpoint + RDKit 물성 11개. Chemprop v2 앙상블(FM 아님). `list_endpoints`로 분류/회귀·단위 확인 |

각 모델의 입력 형식, 파라미터, 한계는 해당 manifest의 `description`과 `tasks`에 적혀 있고,
`GET /v1/models/<id>`로 Agent가 그대로 읽습니다. `category`는
`perturbation | cell_embedding | drug_response | pathology | protein | structure | admet | other`입니다.

```jsonc
// 새 모델 호출 예
{"model": "esm2", "task": "embed", "inputs": {"sequences": ["MVLSPADKTNVKAAW..."], "ids": ["HBA"]}, "params": {"per_residue": true}}
{"model": "admet-ai", "task": "predict_admet", "inputs": {"smiles": ["CC(=O)Oc1ccccc1C(=O)O"]}, "params": {"drugbank_percentiles": true}}
{"model": "boltz2", "task": "predict_affinity",
 "inputs": {"entities": [{"type": "protein", "id": "A", "sequence": "MSHHWGYGK..."},
                         {"type": "ligand", "id": "B", "smiles": "CC(=O)Nc1nnc(s1)S(N)(=O)=O"}], "binder": "B"}}
```

## 시작하기

```bash
pip install -e ".[dev]"          # 컨트롤 플레인만. 모델 의존성은 모델별 샌드박스에 설치됩니다
cp .env.example .env             # gated 모델을 쓰려면 HF_TOKEN 설정

fm-serve list                    # 모델, variant, GPU 요구량, 가중치 보유 여부
fm-serve download tahoe-x1       # 가중치 → weights_dir
fm-serve build tahoe-x1          # Docker 이미지 (또는 venv)
fm-serve run tahoe-x1 embed -i h5ad_path=/abs/cells.h5ad    # 로드 → 추론 → 언로드
fm-serve serve                   # HTTP API (127.0.0.1:8080)
```

`weights_dir`는 `/home/workspace/model_weights`(재시작 후에도 남는 디스크, 저장소 밖)입니다
(`configs/runtime/default.yaml` 또는 `FM_SERVE_WEIGHTS_DIR`). 특히 CPA 체크포인트는 직접 학습한 결과물이라 다시 받을 수 없습니다.
`state_dir`(venv, 로그)는 exec가 가능한 로컬 디스크(`~/.local/share/fm_serve`)에 있어야 하며, 호스트 재시작 후에는
`fm-serve build <id>`로 모델별 venv를 다시 만듭니다.

저장소가 실행 권한이 없는 파일시스템(예: 오브젝트 스토리지 FUSE 마운트)에 있어도 됩니다.
venv, 로그, 워커 상태는 `state_dir`(기본 `~/.local/share/fm_serve`)에 만들어집니다.

## Agent API

| | |
|---|---|
| `GET /v1/models?category=&task=` | 모델 목록, variant별 GPU 요구량·가중치 보유·로드 상태 |
| `GET /v1/models/{id}` | manifest 전체 (입출력 스키마 포함) |
| `POST /v1/predict` | 실행. 로드되어 있지 않으면 자동 로드 |
| `POST /v1/models/{id}/load` · `/unload` · `/download` | 명시적 제어 |
| `GET /v1/instances` · `GET /v1/gpus` | 실행 중인 인스턴스, GPU 예약 현황 |

```jsonc
// POST /v1/predict
{"model": "tahoe-x1", "variant": "70m", "task": "embed",
 "inputs": {"h5ad_path": "/data/cells.h5ad"},     // 큰 데이터는 경로로 전달
 "params": {"batch_size": 64},
 "keep_alive_s": 0}                               // 0: 끝나면 즉시 GPU 반납, 음수: 고정, 생략: 모델 기본 TTL

// 응답
{"status": "ok", "model": "tahoe-x1", "variant": "70m", "task": "embed",
 "outputs": {"n_cells": 500, "embedding_dim": 512},                  // 작은 결과는 인라인
 "artifacts": [{"name": "embeddings", "path": ".../embeddings.npy", "format": "npy", "shape": [500, 512]},
               {"name": "embeddings_index", "path": ".../embeddings.index.json", "format": "json"}],
 "metrics": {"cold_start": true, "load_seconds": 14.1, "inference_seconds": 1.0, "gpu_peak_mb": 1916.5},
 "instance": {"id": "tahoe-x1-2c38cfef", "gpu_indices": [0], "released": true}}
```

오류는 `{"status": "error", "error": {"type", "message"}}` 형식입니다.
404 모르는 모델/variant, 422 잘못된 입력, 424 가중치를 받을 수 없음(예: gated), 503 GPU 부족, 500 모델 실패.

Docker 백엔드에서는 입력 경로가 `data_dir` 안에 있어야 샌드박스에서 보입니다
(가중치는 읽기 전용, `data_dir`은 읽기/쓰기로 같은 절대 경로에 마운트됩니다).

## GPU 스케줄링

- manifest의 `resources.gpu.memory_mb`(실측 피크 + 여유)로 예약합니다. `best_fit`은 들어갈 수 있는 GPU 중 가장 빡빡한 곳에 배치합니다.
- 자리가 없으면 유휴 인스턴스를 오래 안 쓴 순서로, 필요한 만큼만 내립니다. 요청 처리 중이거나 고정(`keep_alive_s < 0`)된 인스턴스는 내리지 않습니다.
- `respect_external_usage: true`이면 fm-serve가 띄우지 않은 프로세스의 GPU 사용량도 반영합니다.
- 워커가 죽으면 reaper가 감지해 예약을 해제합니다.

## 운영

```bash
bash deploy/serve.sh start     # supervisord로 API 서버 기동 (죽으면 자동 재시작, 로그: ~/.local/share/fm_serve/logs/api.log)
bash deploy/serve.sh status    # 상태
bash deploy/serve.sh restart   # manifest를 고친 뒤에는 재시작해야 레지스트리에 반영됩니다
bash deploy/serve.sh stop
```

`/home`은 exec 비트가 없는 FUSE 마운트라 스크립트는 `bash`로 실행합니다.

컨트롤 플레인 venv는 `~/.local/share/fm_serve/venvs/_control`이고 `fm-serve` 명령이 PATH에 있습니다.
외부 호스트에서 호출하려면 `configs/runtime/default.yaml`의 `api_host`를 `0.0.0.0`으로 바꾸세요.

## 테스트

```bash
/root/.local/share/fm_serve/venvs/_control/bin/python -m pytest -p no:cacheprovider
# 가짜 GPU 인벤토리 + 실제 워커 프로세스(echo 모델). GPU와 모델 가중치가 필요 없습니다
```
