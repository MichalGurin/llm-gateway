FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY llm_gateway_pb2.py llm_gateway_pb2_grpc.py ./

EXPOSE 8000

# Self-healing: probe the Uvicorn event loop through the liveness endpoint. A
# hung/deadlocked loop fails the health check, and the container restart policy
# (restart: unless-stopped in docker-compose.yml) brings it back automatically.
# python:3.12-slim ships no curl/wget, so the probe uses the Python stdlib.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz/liveness', timeout=4).read()"

# Self-healing: gunicorn recycles workers (--max-requests with jitter) to bound
# slow memory leaks. --timeout 0 disables gunicorn's worker timeout because LLM
# streaming responses can legitimately run for minutes; the health check above
# covers deadlocked event loops instead. Keep WEB_CONCURRENCY=1 when
# GRPC_ENABLED=true, since the gRPC server binds in-process per worker.
CMD ["sh", "-c", "exec gunicorn app.main:app -k uvicorn.workers.UvicornWorker --host 0.0.0.0 --port 8000 --workers ${WEB_CONCURRENCY:-1} --max-requests 10000 --max-requests-jitter 1000 --timeout 0 --graceful-timeout 60 --worker-tmp-dir /dev/shm --access-logfile - --error-logfile -"]