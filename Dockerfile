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

ARG EMBEDDINGS_MODEL=intfloat/multilingual-e5-small
ENV EMBEDDINGS_MODEL=$EMBEDDINGS_MODEL
RUN python -c "from langchain_huggingface import HuggingFaceEmbeddings; HuggingFaceEmbeddings(model_name='$EMBEDDINGS_MODEL', model_kwargs={'device': 'cpu'})"

ARG PRELOAD_RERANKER=false
ARG RERANKER_MODEL=cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
RUN if [ "$PRELOAD_RERANKER" = "true" ]; then python -c "from sentence_transformers import CrossEncoder; CrossEncoder('$RERANKER_MODEL', device='cpu')"; fi

ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    UVICORN_WORKERS=1

COPY . .

RUN mkdir -p docs chroma_db

EXPOSE 8080

CMD ["sh", "-c", "if [ ! -f /app/chroma_db/chroma.sqlite3 ]; then echo 'Sincronizando ChromaDB do bucket...'; if [ -f /mnt/chroma_bucket/chroma_db/chroma.sqlite3 ]; then cp -r /mnt/chroma_bucket/chroma_db/* /app/chroma_db/; elif [ -f /mnt/chroma_bucket/chroma.sqlite3 ]; then cp -r /mnt/chroma_bucket/* /app/chroma_db/; fi; echo 'ChromaDB pronto!'; fi && exec uvicorn main:app --host 0.0.0.0 --port ${PORT:-8080} --workers ${UVICORN_WORKERS:-1} --timeout-keep-alive 75 --timeout-graceful-shutdown 30"]
