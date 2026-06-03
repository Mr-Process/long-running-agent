# Worker image for the durable spine. Build: docker build -t lra-worker .
# Run (against a Temporal server): docker run --rm -e LRA_TEMPORAL_ADDRESS=host:7233 lra-worker
FROM python:3.12-slim

# uv for fast, reproducible installs.
COPY --from=ghcr.io/astral-sh/uv:0.11.8 /uv /usr/local/bin/uv

WORKDIR /app

# Install dependencies first (better layer caching).
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH"

# Default: serve missions as a Temporal worker.
CMD ["lra", "worker"]
