# CUDA-enabled PyTorch base image — comes with a GPU build of torch already
# installed, so `pip install ultralytics` on top of it will NOT downgrade
# to a CPU-only torch (ultralytics only requires torch>=1.8.0).
FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime

WORKDIR /app

# System libs needed by opencv-python-headless / ultralytics at runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app

# Place best.pt at ./app/best.pt when building, OR set MODEL_URL at runtime
# to have the container download it on startup (see README).
ENV MODEL_PATH=/app/app/best.pt
ENV ALERTS_DIR=/app/alerts

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]