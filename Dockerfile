# Production container for the bondlab pricing engine.
#
# Reproducibility contract:
#   * base image pinned by content digest, so the build is byte-identical even
#     if the tag is later re-pushed;
#   * every Python dependency pinned in requirements.lock and installed with
#     --no-deps, so pip resolves nothing at build time;
#   * builder and runtime stages separated, so the final image carries no
#     build toolchain and no pip cache;
#   * runs as a non-root user.
#
# Build:  docker build -t bondlab:1.0.0 .
# Run:    docker run --rm bondlab:1.0.0            # full demo + benchmark
#         docker run --rm bondlab:1.0.0 test       # full automated test suite
#         docker run --rm bondlab:1.0.0 --size 50000

# ---------------------------------------------------------------- builder ---
FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV PIP_NO_CACHE_DIR=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

# Dependency layer first: it is invalidated only when the lockfile changes.
COPY requirements.lock ./
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade "pip==26.2.1" "setuptools==80.9.0" "wheel==0.45.1" \
 && /opt/venv/bin/pip install --no-deps -r requirements.lock

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN /opt/venv/bin/pip install --no-deps .

# ----------------------------------------------------------------- runtime ---
FROM python:3.12.11-slim-bookworm@sha256:519591d6871b7bc437060736b9f7456b8731f1499a57e22e6c285135ae657bf7 AS runtime

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PATH="/opt/venv/bin:${PATH}"

# Keep BLAS/OpenMP single-threaded. The kernel is memory-bandwidth bound, so
# threading buys little, and identical numbers across machines matter more
# here than the last few percent of throughput.
ENV OMP_NUM_THREADS=1
ENV OPENBLAS_NUM_THREADS=1
ENV MKL_NUM_THREADS=1

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN chmod 0755 /usr/local/bin/docker-entrypoint.sh \
 && useradd --create-home --uid 10001 bondlab \
 && chown -R bondlab:bondlab /app

USER bondlab

HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD ["python", "-c", "import bondlab, sys; sys.exit(0 if bondlab.__version__ else 1)"]

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD []
