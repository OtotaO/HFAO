FROM python:3.10-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir uv

# Dependencies first (cached layer), then the project itself. hatchling
# needs README.md and packages/hfao to build hfao, so they must be in the
# context before the project is installed.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project

COPY README.md ./
COPY packages/hfao packages/hfao
COPY apps/cockpit apps/cockpit
RUN uv sync --frozen --no-dev --all-extras

# apps/ is not part of the hfao wheel; `hfao up` imports apps.cockpit from
# the image's /app directory.
ENV PYTHONPATH=/app

EXPOSE 7860

# --no-sync: the environment is complete; do not re-resolve at start-up.
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "hfao", "up"]
