"""Ingestion pipeline: PDF + CFR XML -> heading-based chunks -> embeddings -> Azure AI Search.

Usage:
    uv run python -m api.ingest ingest            # chunk, embed, upload everything in data/
    uv run python -m api.ingest ingest --dry-run  # chunk only, print stats, no API calls
    uv run python -m api.ingest search "lockout tagout training"
"""

import argparse
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pymupdf4llm
from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    HnswAlgorithmConfiguration,
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
    VectorSearch,
    VectorSearchProfile,
)
from azure.search.documents.models import VectorizedQuery
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

CHAT_MODEL = "gpt-6-luna-1"  # Azure deployment name, used by the API endpoints
EMBEDDING_MODEL = "text-embedding-ada-002"  # Azure deployment name
EMBEDDING_DIMENSIONS = 1536
EMBED_BATCH_SIZE = 64
UPLOAD_BATCH_SIZE = 100

# Sections longer than this are split further, with overlap, inside the same heading.
MAX_CHUNK_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100

INDEX_NAME = os.getenv("AZURE_SEARCH_INDEX", "osha-docs")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Section:
    """Text under one heading, before token splitting."""
    heading_path: list[str]
    text: str
    page: int | None = None      # first page of the section (PDF only)
    page_end: int | None = None  # last page of the section (PDF only)


@dataclass
class Document:
    doc_id: str
    title: str
    source_path: str
    source_type: str  # "pdf" or "cfr_xml"
    sections: list[Section] = field(default_factory=list)


def make_doc_id(path: Path) -> str:
    # Azure AI Search keys allow letters, digits, _, - and =
    return re.sub(r"[^A-Za-z0-9_\-=]", "_", path.stem)


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# PDF loader: pymupdf4llm turns each page into Markdown with # headings
# ---------------------------------------------------------------------------

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def clean_markdown(s: str) -> str:
    s = re.sub(r"</?(mark|u|b|i|em|strong|sup|sub)>", "", s)
    s = s.replace("**", "").replace("�", "")
    return s


def load_pdf(path: Path) -> Document:
    meta_title = (pymupdf.open(path).metadata or {}).get("title", "").strip()
    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True, show_progress=False)

    doc = Document(make_doc_id(path), meta_title or path.stem,
                   str(path.relative_to(PROJECT_ROOT)), "pdf")
    # Heading levels from PDF font sizes are unreliable, so don't nest by level. A heading
    # only nests under the previous one when no body text sits between them
    # (e.g. "Appendix A." directly followed by "Behavior of Hydrocarbon Gases...").
    path_: list[str] = []
    buf: list[str] = []
    start_page = end_page = 1

    def flush():
        text = "\n".join(buf).strip()
        if text:
            doc.sections.append(Section(list(path_), text, start_page, end_page))
        buf.clear()

    for i, page in enumerate(pages, start=1):
        page_no = page["metadata"].get("page_number") or page["metadata"].get("page") or i
        for line in clean_markdown(page["text"]).splitlines():
            m = _HEADING_RE.match(line.strip())
            if m:
                heading = clean_ws(m.group(2))
                if not heading:
                    continue
                had_body = bool(buf)
                flush()
                path_[:] = [heading] if had_body else path_ + [heading]
                start_page = end_page = page_no
            elif line.strip():
                if not buf:
                    start_page = page_no
                buf.append(line)
                end_page = page_no
    flush()
    return doc


# ---------------------------------------------------------------------------
# CFR XML loader (eCFR section export: <DIV8 TYPE="SECTION">)
# ---------------------------------------------------------------------------

def fix_mojibake(raw: bytes) -> str:
    """These eCFR files are UTF-8 encoded twice ('Â§' instead of '§'). Undo once if so."""
    text = raw.decode("utf-8")
    try:
        return text.encode("latin-1").decode("utf-8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text  # already correct


def render(el: ET.Element) -> str:
    """Element -> plain text. Tables become one 'cell | cell' line per row."""
    if el.tag == "TABLE":
        rows = []
        cap = el.find("CAPTION")
        if cap is not None:
            rows.append(clean_ws("".join(cap.itertext())))
        for tr in el.iter("TR"):
            cells = [clean_ws("".join(c.itertext())) for c in tr if c.tag in ("TD", "TH")]
            if any(cells):
                rows.append(" | ".join(cells))
        return "\n".join(rows)
    if any(child.tag == "TABLE" for child in el.iter()) and el.tag != "TABLE":
        parts = []
        if el.text and el.text.strip():
            parts.append(clean_ws(el.text))
        for child in el:
            parts.append(render(child))
            if child.tail and child.tail.strip():
                parts.append(clean_ws(child.tail))
        return "\n".join(p for p in parts if p)
    return clean_ws("".join(el.itertext()))


_HEADING_TAGS = {"HD1": 1, "HD2": 2, "HD3": 3}
_TOP_PARA_RE = re.compile(r"^\(([a-z])\)\s*")


def _paragraph_label(el: ET.Element, text: str, letter: str) -> str:
    """'(a) Scope, application, and purpose' from the italic run, or the opening words."""
    italic = el.find("I")
    if italic is not None and (italic.text or "").strip():
        label = clean_ws(italic.text)
    else:
        rest = _TOP_PARA_RE.sub("", text)
        label = re.split(r"[.—:]", rest, maxsplit=1)[0]
        if len(label) > 80:
            label = label[:80].rsplit(" ", 1)[0] + "…"
    return f"({letter}) {label.rstrip('.')}".strip()


def _table_caption(el: ET.Element) -> str | None:
    """Caption of a standalone table block (DIV/TABLE with a CAPTION), else None."""
    if el.tag not in ("DIV", "TABLE"):
        return None
    cap = el.find(".//CAPTION")
    return clean_ws("".join(cap.itertext())) if cap is not None else None


def _flatten_blocks(root: ET.Element):
    """Yield block elements; descend into wrappers (EXTRACT/DIV) that contain headings."""
    for el in root:
        if el.tag in ("EXTRACT", "DIV") and any(c.tag in _HEADING_TAGS for c in el.iter()):
            yield from _flatten_blocks(el)
        else:
            yield el


def load_cfr_xml(path: Path) -> Document:
    root = ET.fromstring(fix_mojibake(path.read_bytes()))
    head = root.find("HEAD")
    title = clean_ws("".join(head.itertext())) if head is not None else path.stem
    doc = Document(make_doc_id(path), title, str(path.relative_to(PROJECT_ROOT)), "cfr_xml")

    headings: list[tuple[int, str]] = []  # (level, heading); (a)/(b) paragraphs are level 1
    buf: list[str] = []
    expected = "a"  # next top-level paragraph letter: (a), (b), ...

    def current_path() -> list[str]:
        return [title] + [h for _, h in headings]

    def flush():
        text = "\n".join(b for b in buf if b).strip()
        if text:
            doc.sections.append(Section(current_path(), text))
        buf.clear()

    def set_heading(level: int, heading: str):
        headings[:] = [(lv, h) for lv, h in headings if lv < level] + [(level, heading)]

    for el in _flatten_blocks(root):
        if el.tag in ("HEAD", "CITA"):
            continue
        if el.tag in _HEADING_TAGS:
            flush()
            heading = render(el)
            if heading.lower().startswith("appendix"):
                set_heading(0, heading)  # replaces any (a)/(b) paragraph heading
                expected = None          # appendices don't use (a), (b) numbering
            elif expected:
                set_heading(2, heading)  # heading inside the body, e.g. a table title
            else:
                set_heading(_HEADING_TAGS[el.tag], heading)  # sub-heading in an appendix
            continue
        text = render(el)
        caption = _table_caption(el)
        if caption:
            # Captioned tables get their own section; text after them stays in the
            # surrounding paragraph's section.
            flush()
            doc.sections.append(Section(current_path() + [caption], text))
            continue
        if el.tag == "P" and expected:
            m = _TOP_PARA_RE.match(text)
            if m and m.group(1) == expected:
                flush()
                set_heading(1, _paragraph_label(el, text, expected))
                expected = chr(ord(expected) + 1)
        buf.append(text)
    flush()
    return doc


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

_splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
    encoding_name="cl100k_base",
    chunk_size=MAX_CHUNK_TOKENS,
    chunk_overlap=CHUNK_OVERLAP_TOKENS,
)


def chunk_document(doc: Document) -> list[dict]:
    chunks = []
    for section in doc.sections:
        for part in _splitter.split_text(section.text):
            chunks.append({
                "id": f"{doc.doc_id}-{len(chunks):04d}",
                "doc_id": doc.doc_id,
                "doc_title": doc.title,
                "source_path": doc.source_path,
                "source_type": doc.source_type,
                "section": section.heading_path[-1] if section.heading_path else doc.title,
                "section_path": " > ".join(section.heading_path),
                "page": section.page,
                "page_end": section.page_end,
                "chunk_index": len(chunks),
                "content": part,
            })
    return chunks


def embedding_input(chunk: dict) -> str:
    # Prefix with document + heading so a chunk like "(ii) ..." still carries its context.
    return f"{chunk['doc_title']}\n{chunk['section_path']}\n\n{chunk['content']}"


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------

def openai_client() -> OpenAI:
    return OpenAI(
        api_key=os.getenv("API_KEY"),
        base_url="https://vanpn-7464-resource.services.ai.azure.com/openai/v1",
    )


def search_credential():
    key = os.getenv("AZURE_SEARCH_API_KEY")
    return AzureKeyCredential(key) if key else DefaultAzureCredential()


def search_endpoint() -> str:
    endpoint = os.getenv("AZURE_SEARCH_ENDPOINT")
    if not endpoint:
        raise SystemExit("Set AZURE_SEARCH_ENDPOINT in .env (e.g. https://<name>.search.windows.net)")
    return endpoint


def search_client() -> SearchClient:
    return SearchClient(search_endpoint(), INDEX_NAME, search_credential())


def embed(client: OpenAI, texts: list[str]) -> list[list[float]]:
    vectors = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i:i + EMBED_BATCH_SIZE]
        resp = client.embeddings.create(input=batch, model=EMBEDDING_MODEL)
        vectors.extend(d.embedding for d in sorted(resp.data, key=lambda d: d.index))
    return vectors


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def build_index() -> SearchIndex:
    fields = [
        SimpleField(name="id", type=SearchFieldDataType.String, key=True),
        SimpleField(name="doc_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="doc_title", type=SearchFieldDataType.String),
        SimpleField(name="source_path", type=SearchFieldDataType.String),
        SimpleField(name="source_type", type=SearchFieldDataType.String, filterable=True, facetable=True),
        SearchableField(name="section", type=SearchFieldDataType.String, filterable=True),
        SearchableField(name="section_path", type=SearchFieldDataType.String),
        SimpleField(name="page", type=SearchFieldDataType.Int32, filterable=True, sortable=True),
        SimpleField(name="page_end", type=SearchFieldDataType.Int32, filterable=True),
        SimpleField(name="chunk_index", type=SearchFieldDataType.Int32, sortable=True),
        SearchableField(name="content", type=SearchFieldDataType.String, analyzer_name="en.microsoft"),
        SearchField(
            name="content_vector",
            type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
            searchable=True,
            vector_search_dimensions=EMBEDDING_DIMENSIONS,
            vector_search_profile_name="default-vector-profile",
        ),
    ]
    vector_search = VectorSearch(
        algorithms=[HnswAlgorithmConfiguration(name="default-hnsw")],
        profiles=[VectorSearchProfile(name="default-vector-profile", algorithm_configuration_name="default-hnsw")],
    )
    return SearchIndex(name=INDEX_NAME, fields=fields, vector_search=vector_search)


def ensure_index():
    SearchIndexClient(search_endpoint(), search_credential()).create_or_update_index(build_index())


def delete_existing_chunks(sc: SearchClient, doc_id: str):
    """Remove a document's old chunks so re-ingesting a shorter version leaves no strays."""
    old = [{"id": r["id"]} for r in sc.search(search_text="*", filter=f"doc_id eq '{doc_id}'", select=["id"])]
    for i in range(0, len(old), UPLOAD_BATCH_SIZE):
        sc.delete_documents(old[i:i + UPLOAD_BATCH_SIZE])


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def load_all(data_dir: Path = DATA_DIR) -> list[Document]:
    docs = [load_pdf(p) for p in sorted(data_dir.rglob("*.pdf"))]
    docs += [load_cfr_xml(p) for p in sorted(data_dir.rglob("*.xml"))]
    return docs


def ingest(dry_run: bool = False):
    docs = load_all()
    all_chunks = {d.doc_id: chunk_document(d) for d in docs}

    for d in docs:
        print(f"{d.source_type:8} {d.doc_id:14} {len(d.sections):3} sections "
              f"{len(all_chunks[d.doc_id]):4} chunks  {d.title[:60]}")
    print(f"Total: {len(docs)} documents, {sum(map(len, all_chunks.values()))} chunks")
    if dry_run:
        return

    ensure_index()
    oc, sc = openai_client(), search_client()
    for doc_id, chunks in all_chunks.items():
        vectors = embed(oc, [embedding_input(c) for c in chunks])
        for c, v in zip(chunks, vectors):
            c["content_vector"] = v
        delete_existing_chunks(sc, doc_id)
        for i in range(0, len(chunks), UPLOAD_BATCH_SIZE):
            results = sc.upload_documents(chunks[i:i + UPLOAD_BATCH_SIZE])
            failed = [r.key for r in results if not r.succeeded]
            if failed:
                print(f"  {doc_id}: failed to upload {failed}")
        print(f"Uploaded {doc_id}: {len(chunks)} chunks")


def hybrid_search(query: str, top: int = 5, source_type: str | None = None) -> list[dict]:
    """Keyword (BM25) + vector search, merged by Azure AI Search with Reciprocal Rank Fusion."""
    vector = embed(openai_client(), [query])[0]
    results = search_client().search(
        search_text=query,
        vector_queries=[VectorizedQuery(vector=vector, k_nearest_neighbors=50, fields="content_vector")],
        filter=f"source_type eq '{source_type}'" if source_type else None,
        select=["doc_title", "section_path", "page", "page_end", "source_path", "content"],
        top=top,
    )
    return [dict(r) for r in results]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ing = sub.add_parser("ingest", help="chunk, embed and upload all files in data/")
    p_ing.add_argument("--dry-run", action="store_true", help="chunk only; no API calls")
    p_s = sub.add_parser("search", help="run a hybrid search")
    p_s.add_argument("query")
    p_s.add_argument("--top", type=int, default=5)
    p_s.add_argument("--type", choices=["pdf", "cfr_xml"], help="filter by source type")
    args = parser.parse_args()

    if args.cmd == "ingest":
        ingest(dry_run=args.dry_run)
    else:
        for r in hybrid_search(args.query, args.top, args.type):
            page = f"p.{r['page']}" if r["page"] else ""
            print(f"[{r['@search.score']:.4f}] {r['doc_title']} | {r['section_path']} {page}")
            print(f"    {r['content'][:200]}...\n")


if __name__ == "__main__":
    main()
