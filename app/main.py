"""FastAPI entrypoint for the HR/IT Helpdesk Agent (text + voice + minimal UI)."""

import base64
from contextlib import asynccontextmanager
import logging
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from groq import APIConnectionError, AuthenticationError, BadRequestError, RateLimitError
from pydantic import BaseModel, Field

from app.agent import HelpdeskResult, run_helpdesk_agent
from app.rag.ingest import ingest_documents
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
    version="1.0.0",
    description="Guardrailed LangGraph HR/IT Helpdesk Agent with Chroma RAG, custom Postgres MCP, and Voice I/O.",
    lifespan=lifespan,
)


class ChatRequest(BaseModel):
    """Text helpdesk query payload."""

    message: str = Field(..., min_length=1, max_length=4000)
    requester_employee_id: str = Field(default="E102", min_length=1, max_length=32)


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
    """Container healthcheck endpoint."""
    return {"status": "ok"}


def _run_agent_or_http(message: str, requester_employee_id: str) -> HelpdeskResult:
    """Execute helpdesk agent and translate upstream Groq/config failures to HTTP status codes."""
    try:
        return run_helpdesk_agent(message, requester_employee_id)
    except (RuntimeError, AuthenticationError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RateLimitError as exc:
        raise HTTPException(status_code=429, detail="Upstream LLM rate limit reached. Retry shortly.") from exc
    except APIConnectionError as exc:
        raise HTTPException(status_code=502, detail="Unable to reach upstream LLM provider.") from exc
    except BadRequestError as exc:
        raise HTTPException(status_code=400, detail=f"LLM request rejected: {exc}") from exc


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    """Process a text helpdesk query through guardrails -> LangGraph -> PII redaction."""
    result = await run_in_threadpool(
        _run_agent_or_http,
        payload.message,
        payload.requester_employee_id,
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
    audio: UploadFile = File(...),
    requester_employee_id: str = Form(default="E102"),
) -> VoiceResponse:
    """Process a voice query: Groq Whisper STT -> Guardrails + Agent -> edge-tts MP3."""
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
        requester_employee_id,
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
