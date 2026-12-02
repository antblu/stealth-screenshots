FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md ./
COPY app ./app
COPY configuration.yaml system_prompt.txt nanokvm_system_prompt.txt ./

RUN pip install --no-cache-dir . && rm -rf build *.egg-info

RUN groupadd --gid 65532 appuser \
    && useradd --uid 65532 --gid 65532 --create-home --shell /usr/sbin/nologin appuser \
    && chown -R appuser:appuser /app
USER 65532:65532
ENV OMP_THREAD_LIMIT=2

EXPOSE 8000

CMD ["python", "-m", "app.main"]
