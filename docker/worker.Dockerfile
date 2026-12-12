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

# `hfao worker` does not exist yet: where the background workers run is
# SPEC §16 Q-28 (pending). Until then this image exits with "No such
# command 'worker'" instead of pretending to run.
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "hfao", "worker"]
