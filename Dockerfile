FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; HuggingFaceEmbeddings(model_name='all-MiniLM-L6-v2', model_kwargs={'device': 'cpu'})"

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    UVICORN_WORKERS=1

COPY . .

RUN mkdir -p docs chroma_db

EXPOSE 8080

CMD ["sh", "-c", "if [ ! -f /app/chroma_db/chroma.sqlite3 ]; then echo 'Sincronizando ChromaDB do bucket...'; if [ -f /mnt/chroma_bucket/chroma_db/chroma.sqlite3 ]; then cp -r /mnt/chroma_bucket/chroma_db/* /app/chroma_db/; elif [ -f /mnt/chroma_bucket/chroma.sqlite3 ]; then cp -r /mnt/chroma_bucket/* /app/chroma_db/; fi; echo 'ChromaDB pronto!'; fi && exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers ${UVICORN_WORKERS:-1} --timeout-keep-alive 75 --timeout-graceful-shutdown 30"]
