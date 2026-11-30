# syntax=docker/dockerfile:1
# Emcee agent image for LiveKit Cloud: `lk agent create` / `lk agent deploy` upload this folder
# and LiveKit builds and runs it (README → "Cloud deployment"). Nothing secret goes into the
# image: LiveKit Cloud injects LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET, and
# OPENAI_API_KEY and ELEVEN_API_KEY are agent secrets. The turn-detector and noise-cancellation
# models ship inside their Python wheels, so there is nothing to download at build or start time.
# Pinned (Python patch + Debian release + digest) so a rebuild runs exactly what was rehearsed.
FROM python:3.12.12-slim-bookworm@sha256:593bd06efe90efa80dc4eee3948be7c0fde4134606dd40d8dd8dbcade98e669c

ENV PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# Cloud defaults (not secrets):
# * its own dispatch name, so a laptop running run_show.py ("emcee") never gets the cloud's jobs;
# * drain for up to an hour, so a redeploy lets a running show finish instead of cutting Emcee off.
ENV EMCEE_AGENT_NAME=emcee-cloud \
    EMCEE_DRAIN_TIMEOUT=3600

ARG UID=10001
RUN adduser --disabled-password --gecos "" --home /app --shell /sbin/nologin --uid "${UID}" appuser

WORKDIR /app
COPY requirements.txt constraints.txt ./
RUN pip install --only-binary=:all: -r requirements.txt -c constraints.txt

COPY . .
RUN mkdir -p /app/logs && chown -R appuser:appuser /app
USER appuser

# `start` = production mode; LiveKit Cloud health-checks the worker on :8081.
CMD ["python", "agent.py", "start"]
