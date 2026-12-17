# --------------------------------------------------
# Base Image
# --------------------------------------------------

FROM python:3.11-slim


# --------------------------------------------------
# Environment Variables
# --------------------------------------------------

ENV PYTHONDONTWRITEBYTECODE=1

ENV PYTHONUNBUFFERED=1

ENV PIP_NO_CACHE_DIR=1

ENV MODEL_PATH=/app/artifacts/spam_classifier.joblib

ENV SPAM_THRESHOLD=0.5


# --------------------------------------------------
# Working Directory
# --------------------------------------------------

WORKDIR /app


# --------------------------------------------------
# Install System Dependencies
# --------------------------------------------------

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    ca-certificates && \
    rm -rf /var/lib/apt/lists/*


# --------------------------------------------------
# Install Python Dependencies
# --------------------------------------------------

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt


# --------------------------------------------------
# Copy Application Code
# --------------------------------------------------

COPY app/ ./app/

COPY artifacts/ ./artifacts/


# --------------------------------------------------
# Create Non-root User
# --------------------------------------------------

RUN useradd --create-home --uid 10001 appuser && \
    chown -R appuser:appuser /app

USER appuser


# --------------------------------------------------
# Expose Port
# --------------------------------------------------

EXPOSE 8000


# --------------------------------------------------
# Start FastAPI Application
# --------------------------------------------------

CMD [
    "uvicorn",
    "app.main:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8000"
]
