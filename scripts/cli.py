"""CLI runner for the HR/IT Helpdesk Agent (interactive chat, single query, or voice file)."""

import argparse
from pathlib import Path
import sys

from app.agent import run_helpdesk_agent
from app.rag.ingest import ingest_documents
from app.voice.stt import transcribe_audio_file
from app.voice.tts import synthesize_speech


def main() -> None:
    """Run the helpdesk agent from the command line."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="HR/IT Helpdesk Agent CLI")
    parser.add_argument("--employee", default="E102", help="Session requester employee ID (default: E102)")
    parser.add_argument("--question", help="Run a single text question and exit")
    parser.add_argument("--voice-file", type=Path, help="Input audio file for Whisper STT -> Agent -> edge-tts")
    parser.add_argument("--tts-out", type=Path, default=Path("reply.mp3"), help="Output MP3 path for voice mode")
    args = parser.parse_args()

    ingest_documents()

    if args.voice_file:
        transcript = transcribe_audio_file(args.voice_file)
        print(f"[STT Transcript]: {transcript}")
        result = run_helpdesk_agent(transcript, requester_employee_id=args.employee)
        print(f"[Guardrail]: {result.guardrail_status} | [Tools]: {result.tools_used}")
        print(f"[Assistant]: {result.response}")
        audio_bytes = synthesize_speech(result.response)
        args.tts_out.write_bytes(audio_bytes)
        print(f"[TTS Saved]: {args.tts_out}")
        return

    if args.question:
        result = run_helpdesk_agent(args.question, requester_employee_id=args.employee)
        print(f"[Guardrail]: {result.guardrail_status} | [Tools]: {result.tools_used}")
        if result.sources_cited:
            print(f"[Sources]: {', '.join(result.sources_cited)}")
        print(f"\n{result.response}")
        return

    print(f"HR/IT Helpdesk CLI (session employee: {args.employee}). Type 'exit' to quit.")
    while True:
        try:
            prompt = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not prompt or prompt.lower() in {"exit", "quit"}:
            break
        result = run_helpdesk_agent(prompt, requester_employee_id=args.employee)
        print(f"[guardrail={result.guardrail_status} tools={result.tools_used}]")
        print(f"Agent> {result.response}")


if __name__ == "__main__":
    main()
