# ONNX 변환 전후 비교 — exp08_smp_r34_v2_aug_608

- 환경: torch 2.11.0+cu128, onnxruntime 1.32.0, CPU 스레드 8, GPU NVIDIA GeForce RTX 3060
- 입력 608x224, ONNX 파일 97.7 MB

## 정확도 (같은 ROI 입력, CPU)

- 사진 765장, 배터리 114개
- 확률 차이: 최대 1.91e-05, 평균 3.39e-09
- 판정 점수가 달라진 사진: 0장 (최대 차이 0px)
- **사진 판정이 바뀐 수: 0장, 배터리 판정이 바뀐 수: 0개**

## 속도 (모델 추론만, 사진 1장)

| 실행 방식 | 중앙값 ms | p95 ms | PyTorch CPU 대비 |
|---|---|---|---|
| pytorch_cpu | 118.51 | 128.2 | 1.00배 |
| onnxruntime_cpu | 82.28 | 92.06 | 1.44배 |
| pytorch_cuda | 8.71 | 11.98 | 13.61배 |
| pytorch_cuda_fp16 | 8.47 | 10.71 | 13.99배 |
