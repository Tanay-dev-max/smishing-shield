# SMiShing Shield - API container.   Build AFTER training:  python train_models.py
#   docker build -t smishing-shield .
#   docker run -p 8000:8000 smishing-shield        ->  http://localhost:8000/docs
FROM python:3.11-slim

# Tesseract with English + Hindi + Tamil language packs (screenshot OCR)
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-eng tesseract-ocr-hin tesseract-ocr-tam fonts-freefont-ttf fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt
COPY src ./src
COPY api.py app.py ./
COPY web ./web
COPY models ./models
COPY results ./results

ENV PYTHONUNBUFFERED=1
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request as u; u.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
