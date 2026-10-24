FROM python:3.10-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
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
