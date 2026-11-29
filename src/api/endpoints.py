"""FastAPI routes. Registered on the app in main.py via app.include_router(router)."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from api.ingest import CHAT_MODEL, hybrid_search, openai_client

router = APIRouter()
client = openai_client()


@router.get("/")
async def root():
    return {"message": "Hello World"}


@router.get("/items/{item_id}")
async def read_item(item_id: int, q: str = None):
    return {"item_id": item_id, "q": q}


class ChatMsg(BaseModel):
    msg: str
    model: str | None = None  # Optional field
    notes: str | None = None  # Optional field


@router.post("/chat")
def chat(chat_msg: ChatMsg):
    response = client.responses.create(
        model=chat_msg.model or CHAT_MODEL,
        input=chat_msg.msg,
    )
    return response


class CalendarEvent(BaseModel):
    name: str
    date: str
    participants: list[str]


class EventText(BaseModel):
    text: str


@router.post("/calendar")
def create_calendar_event(event_text: EventText) -> CalendarEvent:
    response = client.responses.parse(
        model=CHAT_MODEL,
        input=f"Extract the event information from: {event_text.text}",
        text_format=CalendarEvent,
    )
    return response.output_parsed


class Source(BaseModel):
    n: int  # citation number used in the answer, e.g. [1]
    doc_title: str
    section_path: str
    page: int | None
    page_end: int | None
    source_path: str
    content: str
    score: float


class SearchAnswer(BaseModel):
    answer: str
    sources: list[Source]


RAG_INSTRUCTIONS = """You answer questions about OSHA workplace safety rules using only the numbered sources provided.
Cite every claim with the source number in square brackets, e.g. [1] or [2][3].
If the sources don't contain the answer, say so plainly instead of guessing.
Write plain text with short paragraphs or "-" bullet lists; no Markdown headings."""


@router.get("/search")
def search(query: str, top: int = 5, source_type: Literal["pdf", "cfr_xml"] | None = None) -> SearchAnswer:
    """Hybrid search over the OSHA index, then answer the question from the top chunks."""
    hits = hybrid_search(query, top=top, source_type=source_type)
    sources = [
        Source(
            n=i,
            doc_title=h["doc_title"],
            section_path=h["section_path"],
            page=h["page"],
            page_end=h["page_end"],
            source_path=h["source_path"],
            content=h["content"],
            score=h["@search.score"],
        )
        for i, h in enumerate(hits, start=1)
    ]
    if not sources:
        return SearchAnswer(answer="No matching OSHA documents were found.", sources=[])

    context = "\n\n".join(f"[{s.n}] {s.doc_title} | {s.section_path}\n{s.content}" for s in sources)
    response = client.responses.create(
        model=CHAT_MODEL,
        instructions=RAG_INSTRUCTIONS,
        input=f"Sources:\n\n{context}\n\nQuestion: {query}",
    )
    return SearchAnswer(answer=response.output_text, sources=sources)
