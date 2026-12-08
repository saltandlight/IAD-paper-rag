FROM python:3.11-slim

WORKDIR /app

# 1) CPU 전용 PyTorch 먼저 설치 (기본 torch는 CUDA 포함이라 이미지가 수 GB 커짐)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# 2) 나머지 라이브러리
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 3) 임베딩 모델을 빌드할 때 미리 받아 둠 (컨테이너가 뜰 때마다 받지 않도록)
ARG EMBED_MODEL=BAAI/bge-small-en-v1.5
ENV EMBED_MODEL=${EMBED_MODEL}
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('${EMBED_MODEL}')"

# 4) 코드와 이미 만들어 둔 벡터 DB 복사 (API 키는 넣지 않음 → 실행할 때 --env-file로 전달)
COPY rag_day1.py server.py ./
COPY chroma_db ./chroma_db

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]