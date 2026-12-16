"""Speech-to-Text wrapper using Groq Whisper (whisper-large-v3-turbo)."""

from pathlib import Path

from groq import Groq

from app.config import get_settings


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    client: Groq | None = None,
) -> str:
    """Transcribe raw audio bytes via Groq Whisper API."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")

    settings = get_settings()
    if client is None:
        if not settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured. Please set it in .env.")
        client = Groq(api_key=settings.groq_api_key)

    transcription = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=settings.groq_whisper_model,
        response_format="text",
    )
    if isinstance(transcription, str):
        return transcription.strip()
    return str(getattr(transcription, "text", transcription)).strip()


def transcribe_audio_file(file_path: str | Path, client: Groq | None = None) -> str:
    """Read an audio file from disk and transcribe it via Groq Whisper API."""
    path = Path(file_path)
    return transcribe_audio_bytes(
        audio_bytes=path.read_bytes(),
        filename=path.name,
        client=client,
    )
