# python:3.12-slim as of 2026-11-24, pinned by digest so a rebuild months later
# gets the same base image (docs/remote-compute.md "Docker usage"). 3.12 runs the
# pure-Python sim ~1.35x faster than 3.10 (6.45 -> 4.78 ms per env step).
FROM python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b
RUN apt-get update && apt-get install -y --no-install-recommends git gcc libc6-dev && rm -rf /var/lib/apt/lists/*
ENV POETRY_VIRTUALENVS_CREATE=false PIP_NO_CACHE_DIR=1
RUN pip install poetry==2.1.2 poetry-plugin-export
WORKDIR /app
COPY pyproject.toml poetry.lock ./
RUN poetry export -f requirements.txt --with dev --without-hashes -o /tmp/req.txt \
 && grep -vE '^(torch|nvidia-|triton)' /tmp/req.txt > /tmp/req-cpu.txt \
 && pip install -r /tmp/req-cpu.txt \
 && pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu \
 && rm /tmp/req.txt /tmp/req-cpu.txt
COPY megamek_gym ./megamek_gym
RUN pip install --no-deps -e .
