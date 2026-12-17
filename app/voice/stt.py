"""Speech-to-Text wrapper using Groq Whisper (whisper-large-v3-turbo)."""

from pathlib import Path

from groq import Groq

from app.config import get_settings

MAX_AUDIO_BYTES = 25 * 1024 * 1024  # Groq Whisper API 25 MB upload limit
SUPPORTED_AUDIO_EXTENSIONS = {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".wav", ".webm"}


def transcribe_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    client: Groq | None = None,
) -> str:
    """Transcribe raw audio bytes via Groq Whisper API."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio payload exceeds the 25 MB Whisper limit.")

    ext = Path(filename or "audio.wav").suffix.lower()
    if ext and ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise ValueError(f"Unsupported audio format '{ext}'. Supported: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}")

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
