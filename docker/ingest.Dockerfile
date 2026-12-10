FROM python:3.10-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

# Dependencies first (cached layer), then the project itself. hatchling
# needs README.md and packages/hfao to build hfao.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --all-extras --no-install-project

COPY README.md ./
COPY packages/hfao packages/hfao
RUN uv sync --frozen --no-dev --all-extras

EXPOSE 4318

# --no-sync: the environment is complete; do not re-resolve at start-up.
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "python", "-m", "hfao.ingest.server"]
