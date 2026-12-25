"""FastAPI entrypoint for the HR/IT Helpdesk Agent (text + voice + minimal UI)."""

import base64
from collections import Counter
from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import uuid

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from groq import APIConnectionError, AuthenticationError, BadRequestError, RateLimitError
import psycopg
from pydantic import BaseModel, Field

from app.agent import HelpdeskResult, run_helpdesk_agent
from app.auth import issue_session_token, verify_session_token
from app.config import get_settings
from app.rag.ingest import get_chroma_collection, ingest_documents
from app.rate_limit import SlidingWindowRateLimiter
from app.voice.stt import transcribe_audio_bytes
from app.voice.tts import synthesize_speech_async

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger("app.main")

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Ensure HR/IT policy docs are indexed into Chroma on startup."""
    try:
        chunk_count = await run_in_threadpool(ingest_documents)
        logger.info("Policy knowledge base ready (%d chunks).", chunk_count)
    except Exception as exc:
        logger.warning("Startup policy ingestion skipped/failed: %s", exc)
    yield


app = FastAPI(
    title="HR/IT Helpdesk Agent",
    version="1.1.0",
    description="Guardrailed LangGraph HR/IT Helpdesk Agent with Chroma RAG, custom Postgres MCP, and Voice I/O.",
    lifespan=lifespan,
)

_init_settings = get_settings()
_rate_limiter = SlidingWindowRateLimiter(
    max_requests=_init_settings.rate_limit_requests,
    window_seconds=_init_settings.rate_limit_window_seconds,
)


@app.middleware("http")
async def security_headers_middleware(request: Request, call_next):
    """Attach baseline security headers and request correlation ID to every response."""
    req_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    response = await call_next(request)
    response.headers.setdefault("X-Request-ID", req_id)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


class TokenRequest(BaseModel):
    """Issue a signed HMAC session token for an employee ID."""

    employee_id: str = Field(..., min_length=1, max_length=32)


class TokenResponse(BaseModel):
    """Signed session token response."""

    employee_id: str
    token: str
    token_type: str = "Bearer"


class ChatRequest(BaseModel):
    """Text helpdesk query payload."""

    message: str = Field(..., min_length=1, max_length=4000)
    requester_employee_id: str = Field(default="E102", min_length=1, max_length=32)
    session_id: str | None = Field(default=None, max_length=64)


class ChatResponse(BaseModel):
    """Structured helpdesk response payload."""

    request_id: str
    latency_ms: int
    response: str
    requester_employee_id: str
    guardrail_status: str
    guardrail_reason: str | None = None
    tools_used: list[str]
    sources_cited: list[str]
    redacted_items: list[str]


class VoiceResponse(ChatResponse):
    """Voice helpdesk response payload including STT transcript and base64 MP3 audio."""

    transcript: str
    audio_base64: str
    audio_mime_type: str = "audio/mpeg"


@app.get("/", include_in_schema=False)
async def serve_ui():
    """Serve the minimal chat + voice web UI."""
    if not STATIC_INDEX.exists():
        return {"message": "HR/IT Helpdesk API is running. Visit /docs for Swagger UI."}
    return FileResponse(STATIC_INDEX)


@app.get("/health")
async def health() -> dict[str, str]:
    """Container liveness probe endpoint."""
    return {"status": "ok"}


def _check_readiness() -> tuple[bool, dict[str, object]]:
    """Verify Chroma index, Postgres connectivity, and Groq key configuration without leaking secrets."""
    settings = get_settings()
    checks: dict[str, object] = {}

    checks["groq_api_key_configured"] = bool(settings.groq_api_key.strip())

    try:
        collection = get_chroma_collection()
        chunk_count = collection.count()
        checks["chroma"] = {"ok": chunk_count > 0, "chunks": chunk_count}
    except Exception as exc:
        checks["chroma"] = {"ok": False, "error": type(exc).__name__}

    try:
        with psycopg.connect(settings.database_url, connect_timeout=3) as conn:
            conn.execute("SELECT 1")
        checks["postgres"] = {"ok": True}
    except Exception as exc:
        checks["postgres"] = {"ok": False, "error": type(exc).__name__}

    chroma_ok = bool(isinstance(checks["chroma"], dict) and checks["chroma"].get("ok"))
    pg_ok = bool(isinstance(checks["postgres"], dict) and checks["postgres"].get("ok"))
    ready = bool(checks["groq_api_key_configured"] and chroma_ok and pg_ok)
    return ready, checks


@app.get("/ready")
async def readiness():
    """Readiness probe verifying Chroma RAG, Postgres, and LLM key configuration."""
    ready, checks = await run_in_threadpool(_check_readiness)
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ready" if ready else "degraded", "checks": checks},
    )


@app.get("/guardrails/stats")
async def guardrail_stats() -> dict[str, object]:
    """Return aggregated guardrail & authorization audit counts without raw prompt text."""
    audit_path = get_settings().logs_dir / "guardrail_events.jsonl"
    if not audit_path.exists():
        return {"total_events": 0, "by_layer": {}, "by_decision": {}, "recent_events": []}

    by_layer: Counter[str] = Counter()
    by_decision: Counter[str] = Counter()
    recent: list[dict[str, str]] = []
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        layer = str(ev.get("layer", "unknown"))
        decision = str(ev.get("decision", "unknown"))
        by_layer[layer] += 1
        by_decision[decision] += 1
        recent.append(
            {
                "timestamp": str(ev.get("timestamp", "")),
                "layer": layer,
                "decision": decision,
                "reason": str(ev.get("reason", "")),
                "requester_employee_id": str(ev.get("requester_employee_id", "unknown")),
            }
        )

    return {
        "total_events": sum(by_layer.values()),
        "by_layer": dict(by_layer),
        "by_decision": dict(by_decision),
        "recent_events": recent[-10:],
    }


def _run_agent_or_http(
    message: str,
    requester_employee_id: str,
    session_id: str | None = None,
) -> HelpdeskResult:
    """Execute helpdesk agent and translate upstream Groq/config failures to HTTP status codes."""
    try:
        return run_helpdesk_agent(message, requester_employee_id, session_id=session_id)
    except (RuntimeError, AuthenticationError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Upstream LLM rate limit reached. Retry shortly.") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Unable to reach upstream LLM provider.") from exc
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=f"LLM request rejected: {exc}") from exc


def _enforce_rate_limit(scope: str, key: str) -> None:
    """Apply rolling-window rate limiting and return HTTP 429 with Retry-After when exceeded."""
    allowed, retry_after = _rate_limiter.check(f"{scope}:{key}")
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry later.",
            headers={"Retry-After": str(retry_after)},
        )


def _resolve_requester(fallback_employee_id: str, session_token: str | None) -> str:
    """Verify X-Session-Token when provided, or enforce it when REQUIRE_SESSION_TOKEN=true."""
    if session_token:
        raw = session_token.removeprefix("Bearer ").strip()
        try:
            return verify_session_token(raw)
        except ValueError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
    if get_settings().require_session_token:
        raise HTTPException(
            status_code=401,
            detail="Missing X-Session-Token header (REQUIRE_SESSION_TOKEN is enabled).",
        )
    return fallback_employee_id


@app.post("/auth/token", response_model=TokenResponse)
async def create_session_token(payload: TokenRequest, request: Request) -> TokenResponse:
    """Issue a signed per-employee session token for authenticated API calls."""
    client_host = request.client.host if request.client else "unknown"
    _enforce_rate_limit("auth_token", client_host)
    emp = payload.employee_id.strip().upper()
    return TokenResponse(employee_id=emp, token=issue_session_token(emp))


@app.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    x_session_token: str | None = Header(default=None),
) -> ChatResponse:
    """Process a text helpdesk query through guardrails -> LangGraph -> PII redaction."""
    requester_id = _resolve_requester(payload.requester_employee_id, x_session_token)
    client_host = request.client.host if request.client else "unknown"
    _enforce_rate_limit("chat", f"{requester_id}:{client_host}")
    result = await run_in_threadpool(
        _run_agent_or_http,
        payload.message,
        requester_id,
        payload.session_id,
    )

    return ChatResponse(
        request_id=result.request_id,
        latency_ms=result.latency_ms,
        response=result.response,
        requester_employee_id=result.requester_employee_id,
        guardrail_status=result.guardrail_status,
        guardrail_reason=result.guardrail_reason,
        tools_used=result.tools_used,
        sources_cited=result.sources_cited,
        redacted_items=result.redacted_items,
    )


@app.post("/voice", response_model=VoiceResponse)
async def voice_chat(
    request: Request,
    audio: UploadFile = File(...),
    requester_employee_id: str = Form(default="E102"),
    session_id: str | None = Form(default=None),
    x_session_token: str | None = Header(default=None),
) -> VoiceResponse:
    """Process a voice query: Groq Whisper STT -> Guardrails + Agent -> edge-tts MP3."""
    requester_id = _resolve_requester(requester_employee_id, x_session_token)
    client_host = request.client.host if request.client else "unknown"
    _enforce_rate_limit("voice", f"{requester_id}:{client_host}")
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    try:
        transcript = await run_in_threadpool(
            transcribe_audio_bytes,
            audio_bytes,
            audio.filename or "recording.webm",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, AuthenticationError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Upstream Whisper rate limit reached.") from exc
    except (APIConnectionError, BadRequestError) as exc:
        raise HTTPException(status_code=502, detail=f"Speech transcription error: {exc}") from exc

    if not transcript:
        raise HTTPException(status_code=422, detail="Could not transcribe speech from audio.")

    result = await run_in_threadpool(
        _run_agent_or_http,
        transcript,
        requester_id,
        session_id,
    )

    audio_out = await synthesize_speech_async(result.response)
    audio_b64 = base64.b64encode(audio_out).decode("ascii")

    return VoiceResponse(
        request_id=result.request_id,
        latency_ms=result.latency_ms,
        transcript=transcript,
        response=result.response,
        requester_employee_id=result.requester_employee_id,
        guardrail_status=result.guardrail_status,
        guardrail_reason=result.guardrail_reason,
        tools_used=result.tools_used,
        sources_cited=result.sources_cited,
        redacted_items=result.redacted_items,
        audio_base64=audio_b64,
        audio_mime_type="audio/mpeg",
    )
