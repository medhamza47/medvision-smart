FROM python:3.11-slim
WORKDIR /app
# Installation hors ligne à partir de wheels/ (voir prepare_wheels.sh) ; à défaut, téléchargement depuis PyPI.
COPY requirements-runtime.txt ./
COPY wheels/ /wheels/
RUN if ls /wheels/*.whl >/dev/null 2>&1; then \
      pip install --no-cache-dir --no-index --find-links /wheels torch -r requirements-runtime.txt; \
    else \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-runtime.txt; \
    fi && rm -rf /wheels
COPY app.py .
RUN useradd -m app
USER app
ENV MODELS_DIR=/models TORCH_THREADS=2
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
