# CUDA Docker image for training/evaluating the CW CRNN-CTC pipeline.
#
# Target host: `mrfusion-docker-nvidia`, NVIDIA RTX PRO 6000 Blackwell (sm_120),
# driver 620.73.04 / CUDA 13.5.  The GPU is exposed to containers via NVIDIA CDI,
# so run with:
#
#   docker run --gpus all -it --rm -v "$PWD":/app code-smore-ml:latest \
#       python -m ml.train --out /app/ml/runs/train --device cuda
#   # (or the CDI device form:)
#   docker run --device nvidia.com/gpu=all -it --rm -v "$PWD":/app code-smore-ml:latest \
#       python -m ml.train --out /app/ml/runs/train --device cuda
#
# Build:
#   docker build -f ml/Dockerfile -t code-smore-ml:latest .
#
# IMPORTANT: use a CUDA 12.8+ (cu128) PyTorch image.  Blackwell sm_120 kernels are
# NOT present in the older CUDA 12.4 / PyTorch 2.6 images; cu128+ ships them.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# ffmpeg (decode fallback) + libsndfile1 (soundfile).
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps (torch comes from the base image).
COPY ml/pyproject.toml /app/ml/pyproject.toml
RUN pip install numpy scipy soundfile

# The rest of the pipeline.
COPY ml/ /app/ml/
RUN pip install -e /app/ml

CMD ["python", "-m", "ml.train", "--out", "/app/ml/runs/train", "--device", "cuda"]
