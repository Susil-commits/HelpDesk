"""Text-to-Speech wrapper using edge-tts (free, zero API key)."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import re

import edge_tts

from app.config import get_settings

_MARKDOWN_STRIP_RE = re.compile(r"[*`#>_~]+")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")


def clean_text_for_speech(text: str) -> str:
    """Strip markdown syntax so synthesized speech sounds natural."""
    cleaned = _LINK_RE.sub(r"\1", text)
    cleaned = _MARKDOWN_STRIP_RE.sub("", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


async def synthesize_speech_async(text: str, voice: str | None = None) -> bytes:
    """Convert text into MP3 audio bytes asynchronously using edge-tts."""
    settings = get_settings()
    spoken_text = clean_text_for_speech(text)
    if not spoken_text:
        return b""

    communicate = edge_tts.Communicate(
        text=spoken_text,
        voice=voice or settings.edge_tts_voice,
    )
    chunks: list[bytes] = []
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    return b"".join(chunks)


def synthesize_speech(text: str, voice: str | None = None) -> bytes:
    """Synchronous wrapper for edge-tts synthesis."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(synthesize_speech_async(text=text, voice=voice))

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            asyncio.run,
            synthesize_speech_async(text=text, voice=voice),
        ).result()
