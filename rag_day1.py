"""
1일차: 최소 RAG (프레임워크 없이 단계별로)

  [ingest]  PDF 로드 → 페이지별 텍스트 추출 → 청크 분할 → 임베딩 → Chroma 저장
  [ask]     질문 임베딩 → 유사 청크 top-k 검색 → 프롬프트 구성 → LLM 답변

설치:
    pip install pymupdf sentence-transformers chromadb openai
    (임베딩도 API로 쓰면 sentence-transformers는 생략 가능)

GPU 없이 전부 API로:
    export OPENAI_API_KEY=sk-...
    export EMBED_MODEL=text-embedding-3-small
    export LLM_MODEL=gpt-4o-mini

LLM 설정 (OpenAI 호환 API면 무엇이든 됨):
    # OpenAI
    export OPENAI_API_KEY=sk-...
    export LLM_MODEL=gpt-4o-mini            # 쓰시는 모델명으로
    # 로컬 Ollama
    export OPENAI_BASE_URL=http://localhost:11434/v1
    export OPENAI_API_KEY=ollama
    export LLM_MODEL=qwen2.5:7b

사용법:
    python rag_day1.py ingest                         # papers/ 를 인덱싱 (처음 1번)
    python rag_day1.py ask "PatchCore와 비교해서 최근 제로샷 방법들의 한계는?"
    python rag_day1.py ask "..." --show-context       # 검색된 청크까지 출력 (디버깅용)
    python rag_day1.py ask "..." --k 8
"""

import argparse
import json
import os
import re
from pathlib import Path

# ===== 설정 (2일차 실험에서 바꿔볼 값들) =====
PAPERS_DIR = Path("papers")
DB_DIR = "chroma_db"
COLLECTION = "iad_papers"
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
# 예) BAAI/bge-m3 (로컬, 한/영, CPU면 인덱싱 10~20분)
#     text-embedding-3-small (OpenAI API, GPU 불필요, 30편 기준 몇십 원)
# ※ 임베딩 모델을 바꾸면 반드시 ingest를 다시 실행할 것
CHUNK_SIZE = 1000      # 글자 수
CHUNK_OVERLAP = 150
TOP_K = 5

MAX_PER_PAPER = 1      # 한 논문에서 가져올 최대 청크 수 (0이면 제한 없음)
CANDIDATE_MULT = 4     # 제한 때문에 모자라지 않게 후보를 TOP_K의 몇 배로 뽑을지

LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")

# ---------- 1. 로드 ----------
def load_metadata():
    """collect_papers.py가 만든 metadata.jsonl을 PDF 파일명 기준으로 읽는다."""
    meta = {}
    path = PAPERS_DIR / "metadata.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            if p.get("pdf_path"):
                meta[Path(p["pdf_path"]).name] = p
    return meta


def extract_pages(pdf_path):
    """PDF에서 페이지별 텍스트를 뽑는다. (2단 레이아웃/수식은 여기서 깨지기 쉬움 → 2일차 실험거리)"""
    import pymupdf

    pages = []
    with pymupdf.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text")
            text = re.sub(r"-\n(\w)", r"\1", text)   # 줄 끝 하이픈으로 끊긴 단어 붙이기
            text = re.sub(r"[ \t]*\n[ \t]*", " ", text)  # 줄바꿈 → 공백
            text = re.sub(r"\s{2,}", " ", text).strip()
            if text:
                pages.append((i, text))
    return pages


# ---------- 2. 청킹 ----------
def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """고정 길이 + 겹침 청킹. 가능하면 문장 경계('. ')에서 자른다."""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start + size // 2, end)
            if cut != -1:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        sp = text.find(" ", start, end)  # 겹침 시작이 단어 중간이 되지 않도록
        if sp != -1:
            start = sp + 1
    return [c for c in chunks if len(c) > 50]


# ---------- 3. 임베딩 ----------
_embedder = None


def embed(texts, is_query=False):
    # EMBED_MODEL이 "text-embedding-..."이면 OpenAI 임베딩 API 사용 (GPU 불필요)
    if EMBED_MODEL.startswith("text-embedding"):
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("EMBED_API_KEY") or os.getenv("OPENAI_API_KEY"),
                        base_url="https://api.openai.com/v1")
        out = []
        for s in range(0, len(texts), 100):
            resp = client.embeddings.create(model=EMBED_MODEL, input=texts[s:s + 100])
            out.extend(d.embedding for d in resp.data)
        return out

    # 그 외에는 로컬 sentence-transformers 모델 (GPU 없으면 CPU로 자동 실행)
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder.encode(
        texts, normalize_embeddings=True, batch_size=16, show_progress_bar=not is_query
    ).tolist()


# ---------- 4. 저장 ----------
def get_collection(reset=False):
    import chromadb

    client = chromadb.PersistentClient(path=DB_DIR)
    if reset:
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def ingest():
    meta = load_metadata()
    pdfs = sorted((PAPERS_DIR / "pdfs").glob("*.pdf"))
    print(f"PDF {len(pdfs)}개 처리 시작")

    ids, docs, metas = [], [], []
    for pdf in pdfs:
        m = meta.get(pdf.name, {})
        title = m.get("title") or m.get("title_readme") or pdf.stem
        for page_no, page_text in extract_pages(pdf):
            for j, chunk in enumerate(chunk_text(page_text)):
                ids.append(f"{pdf.stem[:60]}|p{page_no}|c{j}")
                docs.append(chunk)
                metas.append({
                    "title": title,
                    "page": page_no,
                    "arxiv_id": m.get("arxiv_id", ""),
                    "venue": m.get("venue", ""),
                    "published": m.get("published", ""),
                })
        print(f"  {title[:70]}")

    print(f"\n총 청크 {len(docs)}개 → 임베딩 중 ({EMBED_MODEL})")
    vectors = embed(docs)

    col = get_collection(reset=True)
    for s in range(0, len(ids), 500):  # Chroma 배치 한도 때문에 나눠서 저장
        col.add(ids=ids[s:s + 500], documents=docs[s:s + 500],
                embeddings=vectors[s:s + 500], metadatas=metas[s:s + 500])
    print(f"저장 완료 → {DB_DIR}/ ({col.count()} chunks)")


# ---------- 5. 검색 ----------
def retrieve(question, k=TOP_K, max_per_paper=MAX_PER_PAPER):
    """유사도 순으로 후보를 넉넉히 뽑은 뒤, 논문당 max_per_paper개까지만 남겨 k개를 고른다."""
    col = get_collection()
    n_candidates = k * CANDIDATE_MULT if max_per_paper else k
    res = col.query(
        query_embeddings=embed([question], is_query=True),
        n_results=min(n_candidates, col.count()),
    )
    candidates = [
        {"text": d, "meta": m, "score": 1 - dist}
        for d, m, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
    ]
    if not max_per_paper:
        return candidates[:k]

    picked, per_paper = [], {}
    for c in candidates:  # 이미 유사도 높은 순
        title = c["meta"].get("title", "")
        if per_paper.get(title, 0) >= max_per_paper:
            continue
        per_paper[title] = per_paper.get(title, 0) + 1
        picked.append(c)
        if len(picked) == k:
            break
    return picked


# ---------- 6. 생성 ----------
SYSTEM_PROMPT = """당신은 산업 이상 탐지(Industrial Anomaly Detection) 논문을 바탕으로 답하는 연구 보조입니다.
- 반드시 아래 [자료]에 있는 내용만 근거로 답하세요.
- 근거가 된 자료 번호를 문장 끝에 [1], [2]처럼 표시하세요.
- 자료에 답이 없으면 추측하지 말고 "제공된 논문에서 찾을 수 없습니다"라고 답하세요.
- 질문과 같은 언어로 답하세요."""


def build_prompt(question, hits):
    blocks = []
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        blocks.append(f"[{i}] {m['title']} ({m['venue']}, p.{m['page']})\n{h['text']}")
    return f"[자료]\n\n" + "\n\n".join(blocks) + f"\n\n[질문]\n{question}"


def generate(question, hits):
    from openai import OpenAI

    import time

    # OPENAI_API_KEY / OPENAI_BASE_URL 환경변수 사용
    # timeout: 60초 넘게 응답이 없으면 에러로 처리 / max_retries=0: 재시도하며 조용히 기다리지 않음
    client = OpenAI(timeout=60, max_retries=0)
    print(f"\n답변 생성 중... (모델: {LLM_MODEL}, 서버: {client.base_url})")
    from openai import APIStatusError

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_prompt(question, hits)},
    ]
    waits = [5, 15, 30]  # 503(서버 과부하)/429(요청 제한)일 때 기다렸다 재시도할 간격(초)
    for attempt in range(len(waits) + 1):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL, temperature=0, messages=messages
            )
            print(f"(응답 {time.time() - t0:.1f}초)")
            return resp.choices[0].message.content
        except APIStatusError as e:
            if e.status_code in (429, 500, 503) and attempt < len(waits):
                print(f"  서버 응답 {e.status_code} → {waits[attempt]}초 후 재시도 "
                      f"({attempt + 1}/{len(waits)})")
                time.sleep(waits[attempt])
                continue
            raise SystemExit(f"\n[LLM 호출 실패] {e.status_code}: {e.message}\n"
                             "→ 잠시 후 다시 하거나 LLM_MODEL을 다른 모델로 바꿔 보세요.")
        except Exception as e:
            raise SystemExit(f"\n[LLM 호출 실패] {type(e).__name__}: {e}")


def ask(question, k, show_context):
    hits = retrieve(question, k)
    if show_context:
        print("=" * 80, "\n검색된 청크\n" + "=" * 80)
        for i, h in enumerate(hits, 1):
            m = h["meta"]
            print(f"\n[{i}] score={h['score']:.3f} | {m['title'][:60]} | p.{m['page']}")
            print("   " + h["text"][:300].replace("\n", " ") + " ...")
        print("\n" + "=" * 80)

    print("\n" + generate(question, hits))
    print("\n출처:")
    for i, h in enumerate(hits, 1):
        m = h["meta"]
        print(f"  [{i}] {m['title']} — p.{m['page']} (arXiv {m['arxiv_id']})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest")
    q = sub.add_parser("ask")
    q.add_argument("question")
    q.add_argument("--k", type=int, default=TOP_K)
    q.add_argument("--show-context", action="store_true")
    args = ap.parse_args()

    if args.cmd == "ingest":
        ingest()
    else:
        ask(args.question, args.k, args.show_context)
