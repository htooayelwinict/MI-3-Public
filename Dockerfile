FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System deps for curl/jq used in scripts
RUN apt-get update && \
    apt-get install -y --no-install-recommends curl jq && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-base.txt requirements-ml.txt ./
RUN pip install --upgrade pip && \
    pip install -r requirements-base.txt -r requirements-ml.txt

COPY . .

EXPOSE 8000

# REALTIME_ENABLED can be overridden at runtime
ENV REALTIME_ENABLED=true

CMD ["bash", "scripts/run_realtime_stack.sh"]
