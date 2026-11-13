# The CRM mock: Python standard library only, no dependencies to install.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    STATE_FILE=/data/state.json

RUN groupadd --system --gid 10001 crm \
    && useradd --system --uid 10001 --gid 10001 --no-create-home --shell /usr/sbin/nologin crm \
    && mkdir /data \
    && chown 10001:10001 /data

WORKDIR /app
COPY server.py calendar.json ./

# A named volume mounted on /data takes this owner.
USER 10001
EXPOSE 8080
CMD ["python", "server.py"]
