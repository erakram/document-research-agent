"""FastAPI app: upload/list/delete documents, ask questions, and serve the web page."""

import asyncio
import logging
import re
import secrets
import threading
import time
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import groq
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.agent import AgentStepLimitError, build_agent
from app.config import PROJECT_ROOT, Settings
from app.embeddings import Model2VecEmbedder
from app.ingest import SUPPORTED_TYPES, IngestError, chunk_pages, extract_pages
from app.store import DocumentStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("app")

STATIC_DIR = PROJECT_ROOT / "app" / "static"
SAMPLE_DIR = PROJECT_ROOT / "sample_docs"

VISITOR_COOKIE = "visitor_id"
VISITOR_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{32,64}")
VISITOR_COOKIE_MAX_AGE = 24 * 60 * 60  # seconds
PURGE_INTERVAL = 5 * 60  # seconds between sweeps for expired uploads
SHARED = "all-visitors"  # rate limit key for the totals across all visitors


class RateLimiter:
    """Allow a number of events per hour for each key, in memory (one server process)."""

    def __init__(self, per_key: int, total: int, window: float = 3600):
        self.limits = {"key": per_key, SHARED: total}
        self.window = window
        self.events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            for name in [n for n, q in self.events.items() if q and now - q[-1] >= self.window]:
                del self.events[name]  # forget visitors who have gone quiet
            own, shared = self.events[key], self.events[SHARED]
            for events in (own, shared):
                while events and now - events[0] >= self.window:
                    events.popleft()
            if len(own) >= self.limits["key"] or len(shared) >= self.limits[SHARED]:
                return False
            own.append(now)
            shared.append(now)
            return True


def ingest_file(store: DocumentStore, filename: str, data: bytes, owner: str | None = None) -> dict:
    pages = extract_pages(filename, data)
    page_count = pages[-1].number if pages[0].number is not None else None
    return store.add_document(filename, chunk_pages(pages), pages=page_count, owner=owner)


async def purge_expired_uploads(store: DocumentStore, ttl_minutes: float) -> None:
    while True:
        await asyncio.sleep(PURGE_INTERVAL)
        try:
            deleted = await run_in_threadpool(store.delete_expired, ttl_minutes)
            if deleted:
                logger.info("deleted %d expired uploads", deleted)
        except Exception:
            logger.exception("could not delete expired uploads")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    store = getattr(app.state, "store", None) or DocumentStore(
        settings.db_path, Model2VecEmbedder(settings.embedding_model))
    if settings.seed_sample_docs and not store.list_documents():
        for path in sorted(SAMPLE_DIR.glob("*")):
            if path.suffix.lower() in SUPPORTED_TYPES:
                ingest_file(store, path.name, path.read_bytes())
                logger.info("seeded sample document %s", path.name)
    store.delete_expired(settings.upload_ttl_minutes)
    app.state.settings = settings
    app.state.store = store
    app.state.upload_limiter = RateLimiter(settings.max_uploads_per_hour, settings.total_uploads_per_hour)
    app.state.question_limiter = RateLimiter(settings.max_questions_per_hour, settings.total_questions_per_hour)
    app.state.agent = build_agent(settings, store) if settings.groq_api_key else None
    if app.state.agent is None:
        logger.warning("GROQ_API_KEY is not set; /api/ask will return 503.")
    purge_task = asyncio.create_task(purge_expired_uploads(store, settings.upload_ttl_minutes))
    yield
    purge_task.cancel()


app = FastAPI(title="Document Research Agent", lifespan=lifespan)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=6000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)


class CitationOut(BaseModel):
    source_id: str
    document: str
    page: int | None
    text: str


class ToolCall(BaseModel):
    name: str
    arguments: dict


class AskResponse(BaseModel):
    answer: str
    citations: list[CitationOut]
    tool_calls: list[ToolCall]
    latency_ms: int


@app.middleware("http")
async def log_requests(request: Request, call_next):
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:8]
    start = time.perf_counter()
    # An unguessable random id in an HttpOnly cookie is what keeps each browser's documents private.
    cookie = request.cookies.get(VISITOR_COOKIE, "")
    is_known = VISITOR_ID_PATTERN.fullmatch(cookie) is not None
    request.state.visitor = cookie if is_known else secrets.token_urlsafe(32)
    response = await call_next(request)
    if not is_known:
        https = request.headers.get("x-forwarded-proto", request.url.scheme) == "https"
        response.set_cookie(VISITOR_COOKIE, request.state.visitor, max_age=VISITOR_COOKIE_MAX_AGE,
                            httponly=True, samesite="lax", secure=https)
    response.headers["x-request-id"] = request_id
    logger.info("request id=%s %s %s status=%d ms=%.0f", request_id, request.method,
                request.url.path, response.status_code, (time.perf_counter() - start) * 1000)
    return response


@app.get("/api/documents")
def list_documents(request: Request) -> list[dict]:
    return request.app.state.store.list_documents(request.state.visitor)


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile, request: Request) -> dict:
    settings, store, visitor = request.app.state.settings, request.app.state.store, request.state.visitor
    if store.count_uploads(visitor) >= settings.max_docs_per_visitor:
        raise HTTPException(409, f"You can keep up to {settings.max_docs_per_visitor} documents. Delete one first.")
    if not request.app.state.upload_limiter.allow(visitor):
        raise HTTPException(429, "Upload limit reached for this demo. Please try again later.")
    max_bytes = int(settings.max_upload_mb * 1024 * 1024)
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"File is larger than {settings.max_upload_mb:g} MB.")
    filename = Path(file.filename or "upload.txt").name  # drop any path the client sent
    try:
        # Parsing and embedding are CPU work, so keep them off the event loop.
        return await run_in_threadpool(ingest_file, store, filename, data, visitor)
    except IngestError as e:
        raise HTTPException(400, str(e))


@app.delete("/api/documents/{document_id}", status_code=204)
def delete_document(document_id: int, request: Request) -> None:
    if not request.app.state.store.delete_document(document_id, request.state.visitor):
        raise HTTPException(404, "Document not found.")


@app.post("/api/ask", response_model=AskResponse)
async def ask(body: AskRequest, request: Request) -> AskResponse:
    agent = request.app.state.agent
    if agent is None:
        raise HTTPException(503, "The server has no GROQ_API_KEY configured.")
    if not request.app.state.store.list_documents(request.state.visitor):
        raise HTTPException(400, "Upload a document first.")
    if not request.app.state.question_limiter.allow(request.state.visitor):
        raise HTTPException(429, "Question limit reached for this demo. Please try again later.")

    start = time.perf_counter()
    try:
        reply = await run_in_threadpool(agent.ask, body.question, [t.model_dump() for t in body.history],
                                        request.state.visitor)
    except groq.RateLimitError:
        raise HTTPException(429, "The AI service is busy. Please try again in a minute.")
    except groq.APITimeoutError:
        raise HTTPException(504, "The AI service took too long to respond. Please try again.")
    except groq.APIConnectionError:
        raise HTTPException(503, "Could not reach the AI service. Please try again.")
    except groq.AuthenticationError:
        logger.error("Groq rejected the API key.")
        raise HTTPException(503, "The server's AI credentials are invalid.")
    except AgentStepLimitError:
        raise HTTPException(502, "I couldn't work that out. Try rephrasing your question.")
    except groq.APIStatusError as e:
        logger.error("Groq error status=%s: %s", e.status_code, e.message)
        raise HTTPException(502, "The AI service returned an error. Please try again.")

    return AskResponse(
        answer=reply.answer,
        citations=[CitationOut(**vars(c)) for c in reply.citations],
        tool_calls=reply.tool_calls,
        latency_ms=round((time.perf_counter() - start) * 1000),
    )


@app.get("/api/health")
def health(request: Request) -> dict:
    return {"status": "ok", "llm_configured": request.app.state.agent is not None,
            "documents": len(request.app.state.store.list_documents())}


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
