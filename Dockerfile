# 배터리 외관 검사 추론 서버 (CPU)
#
# 빌드:  docker build -t battery-inspector .
# 실행:  docker run --rm -p 8000:8000 -v "%cd%/checkpoints:/app/checkpoints:ro" -v "%cd%/logs:/app/logs" battery-inspector
#        (PowerShell은 %cd% 대신 ${PWD})
#        → http://localhost:8000
#
# 모델 가중치는 이미지에 넣지 않고 checkpoints 폴더를 연결한다 (AIHub 데이터로 학습한 가중치라 배포 범위를 따로 관리).
# 다른 모델로 실행: -e BATTERY_MODEL=roi_unet_224_bce_dice

FROM python:3.11-slim

# OpenCV가 쓰는 시스템 라이브러리
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch는 CPU 버전 (이미지 크기를 줄이고 GPU 없는 검사 PC를 가정)
RUN pip install --no-cache-dir torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ src/
COPY configs/ configs/

ENV PYTHONUNBUFFERED=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "serve:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
