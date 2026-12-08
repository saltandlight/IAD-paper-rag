# IAD Paper RAG

산업 이상 탐지(IAD) 최신 논문을 arXiv에서 모아 두고, 질문하면 논문 내용을 근거로 답해 주는 간단한 RAG입니다.

## 구성

```
collect_papers.py   awesome-industrial-anomaly-detection 목록에서 최신 논문 PDF와 메타데이터 수집 (arXiv API)
rag_day1.py         PDF 파싱 → 청킹 → 임베딩 → ChromaDB 저장 / 검색 → LLM 답변
server.py           FastAPI 서버 (/health, /ask)
Dockerfile          CPU용 이미지
```

- 임베딩: `BAAI/bge-small-en-v1.5` (CPU에서 돌리기 위해 bge-m3 대신 사용, 영어 질문 기준)
- 벡터 DB: ChromaDB
- LLM: OpenAI 호환 API (OpenAI, Gemini, Groq 등 `.env`로 지정)

## 실행

```bash
cp .env.example .env          # API 키 입력
pip install -r requirements.txt

python collect_papers.py -n 30
python rag_day1.py ingest
python rag_day1.py ask "What datasets are commonly used for evaluation?" --show-context
```

API 서버:
```bash
uvicorn server:app --port 8000      # http://localhost:8000/docs
```

Docker:
```bash
docker build -t iad-rag .
docker run -p 8000:8000 --env-file .env iad-rag
```

## API

```
POST /ask
{
  "question": "How do recent zero-shot methods use CLIP for anomaly detection?",
  "top_k": 5,
  "max_per_paper": 2,
  "show_context": false
}
```
답변, 출처(논문 제목·페이지·유사도), 검색/생성 시간(ms)을 돌려줍니다.

## 메모

- 검색 결과 상위권을 같은 논문의 여러 페이지가 차지하는 경우가 있어서, 논문당 가져오는 청크 수를 `max_per_paper`로 제한했습니다.
- 무료 LLM API의 503/429 응답은 몇 번 재시도합니다.
- API 키는 코드와 이미지에 넣지 않고 `.env`로 넘깁니다.

## TODO

- [ ] 평가용 질문 세트로 검색 정확도 측정
- [ ] 청크 크기, 임베딩 모델, 하이브리드 검색 비교
- [ ] EC2 배포