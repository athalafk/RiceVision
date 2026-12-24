FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 HOME=/home/rice
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libglib2.0-0 \
    && apt-get clean && useradd --create-home --uid 10001 rice
COPY requirements.txt requirements-cnn.txt ./
RUN python -m pip install --no-cache-dir -r requirements-cnn.txt
COPY .streamlit/config.toml .streamlit/config.toml
COPY models/ models/
COPY samples/ samples/
COPY app.py style.css vision.py metrics.json smoke_test.py ./
USER rice
RUN python smoke_test.py
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=6s --retries=3 --start-period=45s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read()"
CMD ["python","-m","streamlit","run","app.py","--server.address=0.0.0.0","--server.port=8501"]
