FROM python:3.13-slim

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

# Cockpit, MCP server and, with DuckDB, OTLP ingest (SPEC §16 Q-25).
EXPOSE 7860 4319 4318

# --no-sync: the environment is complete; do not re-resolve at start-up.
ENTRYPOINT ["uv", "run", "--frozen", "--no-sync", "hfao"]

# `hfao up` exits until the control plane has a user, because 0.0.0.0 is
# reachable through a published port (SPEC §16 Q-39). Create one with the same
# image: docker compose run --rm cockpit user add NAME --role owner
# or set HFAO_ADMIN_USER and HFAO_ADMIN_PASSWORD_FILE (Q-49).
CMD ["up", "--host", "0.0.0.0"]
