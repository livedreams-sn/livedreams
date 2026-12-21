# Portable linux/amd64 container for the reference dummy artifact (TZ §5.2 / §5.3 / ADR-002)
FROM python:3.12-slim

WORKDIR /app
RUN useradd --create-home --uid 10001 livecam && \
    mkdir -p /run/livecam /weights && \
    chown -R livecam:livecam /run/livecam /app

COPY pyproject.toml ./
COPY livecam ./livecam
COPY miner_kit ./miner_kit

# Install only the minimal runtime dependencies needed by the artifact I/O contract (no CUDA/SDK bloat)
RUN pip install --no-cache-dir --no-deps . && \
    pip install --no-cache-dir "pydantic>=2.9,<3" "pydantic-settings>=2.6,<3" "websockets>=13,<16"

ENV LIVECAM_SOCKET_PATH=/run/livecam/model.sock
ENV LIVECAM_SHM_DIR=/dev/shm

USER livecam
ENTRYPOINT ["python", "-m", "miner_kit.dummy_artifact.server"]
