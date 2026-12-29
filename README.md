# 원통형 배터리 외관 결함 검사

배터리 사진에서 오염·손상을 픽셀 단위로 찾고, 배터리 1개 단위로 판정하는 검사 시스템.
데이터 분할부터 학습, 비용 기반 판정 기준, 자동 ROI, FastAPI 서버, ONNX 변환까지 다룬다.

**Test 결과** (자동 ROI, 사진 1장이라도 79px 이상이면 NG)

| 지표 | 결과 |
|---|---|
| 놓친 불량 배터리 | 0 / 68 |
| NG로 판정한 정상 배터리 (과검) | 4 / 47 (8.5%) |
| 배터리 1개당 기대 손실 (가정 비용) | 421원 (검사 없음 5,000원) |
| 불량 사진 미검률 | 1.7% |
| 처리 시간 (GPU, 사진 1장 전체 과정) | 약 20~55ms |

68개 중 0개라서 배터리 미검률의 95% 구간은 0~5.3%다. 미검이 없다는 뜻은 아니다.

<p>
<img src="docs/screenshots/demo_1_defect_0438.webp" width="49%" alt="불량 배터리 NG 판정">
<img src="docs/screenshots/demo_2_normal_1057.webp" width="49%" alt="정상 배터리 OK 판정">
</p>

왼쪽은 불량 배터리 438번(NG, 빨간색이 예측한 결함), 오른쪽은 정상 배터리 1057번(6장 모두 OK). 둘 다 Test 배터리.

## 1. 문제

- 데이터: AIHub 배터리 불량 이미지 데이터, 원통형 셀 외관 (1920×1080, 결함 다각형 라벨). 배터리 1개를 여러 각도에서 촬영했다.
- 출하는 배터리 단위로 결정되므로 사진별 결과를 배터리 단위로 모아 판정한다.
- 평가 지표는 배터리 미검률, 과검률, 둘을 비용으로 합친 기대 손실이다.

## 2. 진행 과정

### 배터리 단위 분할

같은 배터리의 다른 각도 사진이 학습과 평가에 섞이면 점수가 부풀 수 있다. AIHub 공식 Training/Validation도 사진 단위로 나뉘어 있어 배터리 757개가 양쪽에 겹친다. 그래서 배터리 ID로 다시 나누고, 분할 간 겹침이 0개인지 스크립트에서 확인한다.

### 정상 배터리 보강

- 처음 고른 3,000장에는 정상 사진이 1,000장 있었지만 배터리로는 27개였고, 모든 사진이 정상인 배터리는 2개뿐이었다. Test에는 하나도 없어 과검률을 잴 수 없었다.
- 원천 라벨 약 20만 개(배터리 759개)에서 쓰지 않은 정상 배터리 236개를 찾아 배터리 단위로 추가했다 (`src/build_splits_v2.py`).
- 불량 배터리를 놓치지 않는 기준에서 정상 배터리 과검이 48개 중 48개에서 1개로 줄었다 (EXP 03 → EXP 06, Validation).

### 실험

| 실험 | 바꾼 것 | 결과 (Validation) |
|---|---|---|
| EXP 03 | 기준 U-Net, 224×224 | 정상 배터리 48/48 과검 |
| EXP 05 | ImageNet 사전학습 ResNet34 인코더 | 새 정상 사진 과검 95% → 17% |
| EXP 06 | 정상 배터리 143개 추가 (모델은 EXP 03과 동일) | 배터리 과검 1/48, 미검 0/66 |
| EXP 07 | 사전학습 + 정상 보강 + 색상 증강 | 작은 결함 사진 미검 31% |
| **EXP 08** | EXP 07에서 입력만 608×224로 변경 | 작은 결함 사진 미검 5.1%, Dice 0.652 |

- 작은 결함은 면적이 배터리 영역의 0.1% 미만인 사진 39장이다. EXP 05의 95% → 17%는 불량 사진의 약 10%를 놓치는 기준, EXP 06~08은 불량 배터리를 놓치지 않는 기준에서 잰 값이다.
- 배터리 영역은 세로가 가로의 약 2.75배라 224×224로 줄이면 세로가 더 많이 뭉개진다. EXP 08은 비율을 살렸지만 입력 픽셀 수도 약 2.7배 늘어서, 개선이 비율 때문이라고 단정할 수는 없다.
- **5.1%는 seed 42 모델 하나의 값이다.** 같은 설정을 seed 43, 44로 다시 학습하면 30.8%, 28.2%였다. 입력 크기의 효과로 보기에는 seed 편차가 크다.

### 판정 기준

기대 손실 = 불량률 × 미검률 × 미검 비용 + (1 − 불량률) × 과검률 × 과검 비용

- 과검 5,000원, 미검 500,000원, 불량률 1%로 가정했다. 실제 비용 자료가 없어 비용 비율 10~1000배, 불량률 0.1~10%에서 민감도를 같이 봤다 (`src/cost_analysis.py`).
- 평가 데이터의 불량 배터리 비율(58%)은 실제 공정과 달라 쓰지 않았다.
- 기준은 확률 0.5 이상인 가장 큰 덩어리의 면적 79px. 손실이 같은 57~110px 구간에서 로그 축 가운데를 골랐다.
- EXP 06과 EXP 08은 기대 손실이 같아 불량 사진 미검률이 낮은 EXP 08을 골랐다 (1.3%, EXP 06은 13.5%).
- 모델과 기준은 Test 평가 전에 `configs/final_decision.yaml`에 고정했다.

## 3. Test 평가

| | 라벨 ROI | 자동 ROI (배포 조건) |
|---|---|---|
| 놓친 불량 배터리 | 0 / 68 | 0 / 68 |
| 과검 정상 배터리 | 3 / 47 | 4 / 47 |
| 기대 손실 (가정) | 316원 | 421원 |
| 픽셀 Dice | 0.635 | 0.634 |

ROI 방식마다 한 번씩 평가했고, 결과를 본 뒤 기준을 바꾸지 않았다. 결함 유형별·크기별 지표는 `reports/exp08_smp_r34_v2_aug_608/final_test*/`에 있다.

과검된 4개는 최고 점수가 83~124px로 모두 기준 바로 위다. 936번은 각도에 따라 빨간 점이 윗면 테두리를 따라 움직인다. 라벨에 없는 작은 찍힘일 수 있지만 실물은 확인하지 못했다.

<img src="docs/screenshots/demo_3_overkill_0936.webp" width="70%" alt="과검 사례 936번">

### 후속 분석: 재검 구간 (Validation)

자동 ROI 상자를 ±3% 안에서 흔들어 사진 765장을 11회씩 추론했다. 판정이 바뀐 배터리 17개 중 16개가 정상이었고, 점수가 0px이던 정상 사진 일부가 80~220px까지 올라갔다. 그래서 두 번째로 높은 사진 점수로 OK / REVIEW(재검) / NG를 나누는 방식을 비교했다. 후보와 선택 규칙은 계산 전에 `docs/recheck_policy_prereg.md`에 정했다.

| 판정 방식 (11회 평균) | 미검 | 과검 | 재검률 | 기대 손실 (95% 구간) |
|---|---|---|---|---|
| 1장이라도 79px 이상이면 NG | 0.27개 | 3.82개 | 0% | 403원 (201~693) |
| 두 번째 점수, 39.5~158px는 재검 | 0.27개 | 1.00개 | 1.8% | 145원 (13~374) |

- 같은 양을 무작위로 재검하면 과검은 3.75개로 거의 그대로다.
- 서버는 3단 판정을 기본으로 쓴다 (`configs/recheck_policy.yaml`). 기존 규칙의 판정도 `binary_decision`으로 같이 돌려준다.
- Validation 배터리 114개에서 정한 방식이고 Test로는 평가하지 않았다. 위의 Test 결과는 기존 규칙 기준이다.
- 자세한 내용은 `docs/recheck_policy_results.md`.

## 4. 시스템

```mermaid
flowchart LR
    A[배터리 사진 여러 장] --> B[자동 ROI]
    B --> C[U-Net ResNet34<br/>608×224]
    C --> D[결함 확률맵]
    D --> E[사진별 최대 결함 덩어리 면적]
    E --> F{두 번째로 높은 점수 s2}
    F -->|s2 < 39.5px| H[OK]
    F -->|39.5 ≤ s2 < 158px| R[REVIEW]
    F -->|s2 ≥ 158px| G[NG]
```

- **자동 ROI** (`src/auto_roi.py`): 실제 라인에는 라벨이 없어 영상처리로 배터리 영역을 찾는다. 채도만 쓰면 회색 배터리에서, 밝기를 더하면 배경이 어두운 사진에서 실패해 주변보다 어두운 정도(black-hat)를 썼다. 4,416장에서 라벨 ROI와 평균 IoU 0.972.
- **서버** (`src/serve.py`): `POST /inspect` 판정, `GET /stats` 검사 기록, `GET /` 업로드 화면, `/docs` API 문서. 사진이 2장 미만이면서 점수가 39.5px 이상이거나, 배터리를 못 찾은 사진이 있으면 자동으로 OK를 내지 않는다.
- **ONNX** (`src/export_onnx.py`): Validation 765장에서 변환 전후 판정이 모두 같았다. 모델 추론만 재면 CPU(8스레드) 118.5ms → 82.3ms, GPU(RTX 3060)는 PyTorch로 8.7ms. 서버 처리 시간은 대부분 모델 밖(이미지 읽기, ROI, 후처리)에서 쓴다.
- **Docker**: CPU용 이미지. 가중치는 이미지에 넣지 않고 폴더로 연결한다. GPU 없는 Windows 노트북에서 빌드와 실행을 확인했고, 사진 1장에 약 0.3~0.6초 걸렸다.

<img src="docs/screenshots/demo_4_history.png" width="70%" alt="검사 기록">

## 5. 실행 방법

Python 3.11 기준. 데이터와 가중치는 AIHub 이용 약관 때문에 저장소에 없다.

```bash
# PyTorch 먼저 (CPU 예시, GPU는 CUDA 버전에 맞게)
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**데이터·가중치 없이 실행되는 것** (저장된 점수 CSV 사용)

```bash
python -m pytest tests
python src/decision_analysis.py --exp exp08_smp_r34_v2_aug_608 --split validation --version _v2
python src/cost_analysis.py --exp exp06_unet_v2 exp07_smp_r34_v2_aug exp08_smp_r34_v2_aug_608
python src/roi_jitter_analysis.py --scores reports/recheck_policy/roi_jitter/roi_jitter_scores.csv
```

**학습과 평가**

AIHub에서 받은 파일을 아래 위치에 둔다.

```
data/raw/selected/images/    all_splits.csv에 있는 사진 3,000장
data/processed/labels/       같은 사진의 라벨 JSON
data/raw/ 아래 아무 곳       VS_Exterior_Img_Datasets_images.zip, VL_Exterior_Img_Datasets_label.zip
```

```bash
python src/build_splits_v2.py        # 정상 배터리 추가, 필요한 사진만 zip에서 꺼냄
python src/train.py --config configs/exp08_smp_r34_v2_aug_608.yaml
python src/score_images.py --exp exp08_smp_r34_v2_aug_608 --split validation --version _v2
python src/final_evaluate.py --split test --allow-test --auto-roi
```

`final_evaluate.py`는 Test 결과 폴더가 이미 있으면 멈춘다. 저장소에 결과가 들어 있어 다시 돌리려면 `--force-rerun`이 필요하다.

**서버** (`checkpoints/exp08_smp_r34_v2_aug_608/`에 `best_model.pth`와 `config.yaml` 필요)

```bash
uvicorn serve:app --app-dir src --port 8000      # http://localhost:8000

docker build -t battery-inspector .
docker run --rm -p 8000:8000 -v "$PWD/checkpoints:/app/checkpoints:ro" battery-inspector
```

`BATTERY_POLICY=binary`로 실행하면 기존 규칙(1장이라도 79px 이상이면 NG)으로 판정한다.

## 6. 한계

- **촬영일과 불량이 겹친다.** 불량은 9월, Test의 정상 배터리는 모두 10월에 촬영됐다. 정상 사진 과검률도 9월 사진 93.8%, 10월 사진 2.8%로 차이가 크다. 모델이 결함이 아니라 사용감이나 촬영 조건에 반응했을 수 있다.
- **평가 배터리가 적다.** Test는 불량 68개, 정상 47개이고 과검률의 95% 구간은 2~17%다.
- **작은 결함은 결과가 흔들린다.** seed에 따라 미검률이 크게 다르고, ROI 위치에도 민감하다. 자동 ROI에서는 Validation 불량 배터리 1개(82번)를 놓쳤다.
- **비용과 불량률은 가정값이다.** 실제 라인 값으로 다시 계산해야 한다.
- **라벨이 의심되는 배터리가 있다.** 581번은 정상 라벨이지만 얼룩이 보인다. 확인할 수 없어 그대로 뒀다.
- **자동 ROI는** 밝은 배경에 배터리 1개가 세로로 놓인 사진을 전제로 한다. 방법을 고를 때 Test 사진도 IoU 비교에 들어갔고, Test를 뺀 비교에서도 순위는 같았다.

## 7. 폴더 구조

```
configs/     실험 설정, 판정 규칙(final_decision.yaml, recheck_policy.yaml)
data/        배터리 단위 분할 CSV
docs/        재검 구간 분석의 사전 기준과 결과, 화면 캡처
notebooks/   01~15 탐색과 초기 실험, 16 학습·평가 실행
reports/     실험별 결과 CSV와 그림
src/         분할, 학습, 평가, 비용 분석, 자동 ROI, 서버, ONNX
tests/       판정 규칙과 API 테스트
```
