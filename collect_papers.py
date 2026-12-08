"""
awesome-industrial-anomaly-detection README에서 최신 논문을 골라
arXiv PDF와 메타데이터를 수집하는 스크립트.

사용법:
    pip install requests
    python collect_papers.py                 # 최신 30편 (arXiv ID 기준)
    python collect_papers.py -n 20           # 20편만
    python collect_papers.py --order readme  # README에 적힌 순서대로
    python collect_papers.py --dry-run       # 목록만 보고 다운로드는 안 함

결과:
    papers/pdfs/<논문 제목>.pdf
    papers/metadata.jsonl   (제목, 저자, 초록, 학회, 카테고리, 날짜 등)
"""

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import requests

README_URL = (
    "https://raw.githubusercontent.com/M-3LAB/"
    "awesome-industrial-anomaly-detection/main/README.md"
)
ARXIV_API = "https://export.arxiv.org/api/query"
ARXIV_PDF = "https://arxiv.org/pdf/{}"
HEADERS = {"User-Agent": "rag-study-paper-collector/0.1 (personal study project)"}
ARXIV_DELAY = 3  # arXiv 권장: 요청 사이 3초 이상

ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})", re.I)
# "+ 제목 [[NeurIPS 2026]](링크)..." 형태
ITEM_RE = re.compile(r"^\+\s*(.+?)\s*\[\[([^\]]+)\]\]\(([^)]+)\)")
CODE_RE = re.compile(r"\[\[(?:code|github|project page)[^\]]*\]\]\(([^)]+)\)", re.I)


def fetch_readme(local_path=None):
    if local_path:
        return Path(local_path).read_text(encoding="utf-8")
    r = requests.get(README_URL, headers=HEADERS, timeout=30)
    r.raise_for_status()
    return r.text


def parse_recent_section(readme):
    """'# Recent research' 섹션에서 arXiv 링크가 있는 논문만 뽑는다."""
    papers, in_recent, section = [], False, None
    for line in readme.splitlines():
        if line.startswith("# "):
            in_recent = line.startswith("# Recent research")
            continue
        if not in_recent:
            continue
        if line.startswith("## "):
            section = line[3:].strip()  # 예: "NeurIPS 2026", "MLLM related"
            continue
        m = ITEM_RE.match(line.strip())
        if not m:
            continue
        aid = ARXIV_RE.search(line)
        if not aid:
            continue  # arXiv 링크 없는 항목(학회 페이지만 있는 것)은 건너뜀
        code = CODE_RE.search(line)
        papers.append({
            "arxiv_id": aid.group(1),
            "title_readme": m.group(1).strip(),
            "venue": m.group(2).strip(),
            "section": section,
            "code_url": code.group(1) if code else None,
        })
    # 같은 논문이 여러 섹션에 나오면 처음 것만 남김
    seen, unique = set(), []
    for p in papers:
        if p["arxiv_id"] not in seen:
            seen.add(p["arxiv_id"])
            unique.append(p)
    return unique


def fetch_arxiv_metadata(ids):
    """arXiv API로 제목/저자/초록/날짜를 한 번에 가져온다."""
    ns = {"a": "http://www.w3.org/2005/Atom"}
    r = requests.get(
        ARXIV_API,
        params={"id_list": ",".join(ids), "max_results": len(ids)},
        headers=HEADERS,
        timeout=60,
    )
    r.raise_for_status()
    meta = {}
    for entry in ET.fromstring(r.text).findall("a:entry", ns):
        raw_id = entry.findtext("a:id", default="", namespaces=ns)
        m = re.search(r"(\d{4}\.\d{4,5})", raw_id)
        if not m:
            continue
        meta[m.group(1)] = {
            "title": " ".join(entry.findtext("a:title", "", ns).split()),
            "authors": [a.findtext("a:name", "", ns) for a in entry.findall("a:author", ns)],
            "abstract": " ".join(entry.findtext("a:summary", "", ns).split()),
            "published": entry.findtext("a:published", "", ns)[:10],
        }
    return meta


def safe_filename(title, max_len=120):
    """논문 제목을 파일명으로 쓸 수 있게 정리한다."""
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', " ", title)  # OS에서 금지된 문자 제거
    name = re.sub(r"\s+", " ", name).strip(" .")
    if len(name) > max_len:
        name = name[:max_len].rsplit(" ", 1)[0]  # 단어 중간에서 안 자르도록
    return name or "untitled"


def download_pdf(arxiv_id, title, out_dir):
    path = out_dir / f"{safe_filename(title)}.pdf"
    if path.exists() and path.stat().st_size > 10_000:
        return path, "skip(이미 있음)"
    r = requests.get(ARXIV_PDF.format(arxiv_id), headers=HEADERS, timeout=60)
    r.raise_for_status()
    if not r.content.startswith(b"%PDF"):
        raise ValueError("PDF가 아닌 응답")
    path.write_bytes(r.content)
    time.sleep(ARXIV_DELAY)
    return path, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=30, help="수집할 논문 수")
    ap.add_argument("--order", choices=["arxiv", "readme"], default="arxiv",
                    help="arxiv: arXiv ID(=게시 시점) 최신순 / readme: README 순서")
    ap.add_argument("--out", default="papers")
    ap.add_argument("--readme", help="로컬 README 경로 (없으면 GitHub에서 받음)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    papers = parse_recent_section(fetch_readme(args.readme))
    if args.order == "arxiv":
        papers.sort(key=lambda p: p["arxiv_id"], reverse=True)
    papers = papers[: args.n]

    print(f"선택된 논문 {len(papers)}편")
    for i, p in enumerate(papers, 1):
        print(f"{i:2d}. [{p['arxiv_id']}] {p['venue']:<22} {p['title_readme'][:70]}")
    if args.dry_run:
        return

    out = Path(args.out)
    pdf_dir = out / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)

    print("\narXiv 메타데이터 가져오는 중...")
    meta = fetch_arxiv_metadata([p["arxiv_id"] for p in papers])
    time.sleep(ARXIV_DELAY)

    ok = 0
    with open(out / "metadata.jsonl", "w", encoding="utf-8") as f:
        for p in papers:
            p.update(meta.get(p["arxiv_id"], {}))
            try:
                title = p.get("title") or p["title_readme"]
                path, status = download_pdf(p["arxiv_id"], title, pdf_dir)
                p["pdf_path"] = str(path)
                ok += 1
            except Exception as e:  # 실패해도 다음 논문 계속
                p["pdf_path"], status = None, f"실패: {e}"
            print(f"  {p['arxiv_id']}  {status}")
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\n완료: PDF {ok}/{len(papers)}편 → {pdf_dir}/, 메타데이터 → {out}/metadata.jsonl")


if __name__ == "__main__":
    main()