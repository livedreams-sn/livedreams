# syntax=docker/dockerfile:1.7
# LiveCam validator images, pinned by uv.lock (build from the repo root):
#
#   docker build -f deploy/docker/Dockerfile --target follower -t livecam-validator:follower .
#   docker build -f deploy/docker/Dockerfile --target full     -t livecam-validator:full .
#
# follower: CPU-only auditor (`livecam validator follow`): core package, no GPU, no model API keys.
# full:     the whole validator CLI (`livecam window run`, `livecam validator commit-bundle`, `livecam weights`)
#           with ffmpeg, CPU torch 2.9 + pyiqa, exactly one OpenCV build (contrib headless) and the CV model files
#           fetched and SHA-256-checked at build time (scripts/fetch-cv-assets.sh).
# Model endpoints, storage and the GPU-node provider come from the environment (deploy/env/*.env.example).

ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.9

FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS base
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --home-dir /var/lib/livecam --shell /usr/sbin/nologin livecam
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY livecam ./livecam
COPY miner_kit ./miner_kit
COPY scripts/fetch-cv-assets.sh ./scripts/fetch-cv-assets.sh

FROM base AS follower
RUN uv sync --frozen --no-dev --no-editable && rm -rf /root/.cache/uv
USER livecam
ENV HOME=/var/lib/livecam LIVECAM_FOLLOWER_STATE_DIR=/var/lib/livecam/follower
VOLUME ["/var/lib/livecam"]
ENTRYPOINT ["livecam"]
CMD ["validator", "follow", "--interval-s", "1200"]

FROM base AS full
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg rsync openssh-client libgl1 libegl1 libgles2 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*
# pyiqa pulls the GUI OpenCV wheel: keep exactly one build (contrib headless has FaceDetectorYN / FaceRecognizerSF)
RUN uv sync --frozen --no-dev --no-editable --extra metrics --extra obs --extra iqa \
    && uv pip uninstall --python /opt/venv/bin/python opencv-python opencv-python-headless opencv-contrib-python \
    && uv pip install --python /opt/venv/bin/python --no-deps "opencv-contrib-python-headless==5.1.0.95" \
    && rm -rf /root/.cache/uv
ENV LIVECAM_CV_ASSETS_DIR=/opt/cv-assets
RUN bash scripts/fetch-cv-assets.sh /opt/cv-assets && chmod -R a+rX /opt/cv-assets \
    && python -c "import cv2, mediapipe, pyiqa, torch; assert hasattr(cv2, 'FaceDetectorYN'); print(cv2.__version__, torch.__version__)" \
    && livecam validator manifest --check > /dev/null
COPY scripts ./scripts
USER livecam
ENV HOME=/var/lib/livecam LIVECAM_STATE_DIR=/var/lib/livecam/state
VOLUME ["/var/lib/livecam"]
ENTRYPOINT ["livecam"]
CMD ["--help"]
