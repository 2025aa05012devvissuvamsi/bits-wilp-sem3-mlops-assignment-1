FROM python:3.15-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

COPY api/ api/
COPY models/heart_model.joblib models/heart_model.joblib

RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 8000

# 0.0.0.0 is needed inside the container; the host decides what is exposed with -p.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
