# Targets: `app` (runtime, no dev tools) and `test` (adds the dev group and the whole repo).
# Both run as an unprivileged user (uid/gid 10001) and write caches under /tmp only.
FROM python:3.12-slim AS base

# UV_NO_CACHE: nothing from the dependency sync may be left behind in the image. HOME is set in
# the final stages, after the sync, so that no root-owned state ends up under it.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    COVERAGE_FILE=/tmp/.coverage \
    MYPY_CACHE_DIR=/tmp/mypy_cache \
    RUFF_CACHE_DIR=/tmp/ruff_cache

COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /usr/local/bin/uv
RUN groupadd --system --gid 10001 voxrelay \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin voxrelay

WORKDIR /app
COPY pyproject.toml uv.lock ./

FROM base AS app
# LOCAL_STT=1 adds the optional `local-stt` extra (faster-whisper and its runtime, several hundred
# MB); the default image does not have it. Both dependency syncs take the same flag: a sync is
# exact, so the second one would otherwise remove what the first installed. Any other value (`yes`,
# `true`) fails the build: it would otherwise silently give an image without the extra.
ARG LOCAL_STT=0
RUN case "$LOCAL_STT" in 0|1|"") ;; *) echo "LOCAL_STT must be 0 or 1" >&2; exit 1 ;; esac
RUN uv sync --frozen --no-dev --no-install-project $(test "$LOCAL_STT" = 1 && echo --extra local-stt) \
    && rm -f /tmp/uv-*.lock
COPY src ./src
COPY migrations ./migrations
RUN uv sync --frozen --no-dev $(test "$LOCAL_STT" = 1 && echo --extra local-stt) \
    && rm -f /tmp/uv-*.lock
# Model cache of the local provider: compose mounts a named volume here (it takes this owner).
RUN mkdir /models && chown 10001:10001 /models
ENV HOME=/tmp
USER 10001

FROM base AS test
# Same switch as the app stage: only the opt-in `local_stt` smoke test needs the extra.
ARG LOCAL_STT=0
RUN case "$LOCAL_STT" in 0|1|"") ;; *) echo "LOCAL_STT must be 0 or 1" >&2; exit 1 ;; esac
RUN uv sync --frozen --no-install-project $(test "$LOCAL_STT" = 1 && echo --extra local-stt) \
    && rm -f /tmp/uv-*.lock
COPY . .
RUN uv sync --frozen $(test "$LOCAL_STT" = 1 && echo --extra local-stt) \
    && rm -f /tmp/uv-*.lock
ENV HOME=/tmp
USER 10001
