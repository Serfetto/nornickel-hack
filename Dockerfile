# Docker image for the ore thin-section classifier.
# The pytorch base image already contains torch/torchvision + CUDA.
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

# OpenCV runtime libraries and a Cyrillic-capable font for PDF reports.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies as a separate layer for Docker cache.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Project code and selected model weights.
COPY . .

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

# Dataset root inside the container; mount external data here with -v.
ENV NORNICK_DATA=/app/data \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

EXPOSE 8501
CMD ["python", "-m", "streamlit", "run", "app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
