FROM python:3.11.9-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Strictly pinned runtime and test dependencies for reproducible builds
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    pandas==2.2.2 \
    scipy==1.13.1 \
    python-dateutil==2.9.0.post0 \
    pytest==8.2.2

COPY src/ ./src/
COPY tests/ ./tests/

# Default one-command execution: runs full automated test suite, prices sample portfolio, and runs benchmark
CMD ["sh", "-c", "pytest -v && python -m src.main --benchmark-size 2000 --workers 4"]
