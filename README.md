# HR / IT Helpdesk Agent

A production-oriented HR & IT Helpdesk AI Agent built with **LangGraph**, **Groq** (`llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, `whisper-large-v3-turbo`), **Chroma** (local ONNX `all-MiniLM-L6-v2` embeddings), a **custom Python MCP server** over Postgres, **edge-tts** voice output, and multi-layered input/output guardrails.

---

## Architecture

```text
Voice input ──▶ STT (Groq Whisper) ──┐
                                     ├──▶ Guardrail Pre-check ──▶ LangGraph Agent ──▶ Guardrail Post-check ──┬──▶ TTS (edge-tts) ──▶ Voice out
Text input ──────────────────────────┘    (Layer 1: regex/keyword,     │              (PII, secret &           │
                                           Layer 2: LLM classifier)    │               salary redaction)       │
                                                                       ├─ search_policy_docs (Chroma RAG, cites source)
                                                                       ├─ lookup_employee_leave_balance (Custom MCP -> Postgres, scoped to requester)
                                                                       └─ create_support_ticket (Postgres / JSON fallback)
```

### Request Lifecycle
1. **Voice Input (optional):** Audio is transcribed via Groq `whisper-large-v3-turbo` (`app/voice/stt.py`).
2. **Layer 1 Pre-Filter (`app/guardrails/injection_filter.py`):** Normalizes Unicode/whitespace and blocks classic prompt injection, mode hijacking, SQL injection, and prompt/DB exfiltration attempts immediately before any LLM call.
3. **Layer 2 Scope & Injection Classifier (`app/guardrails/scope_classifier.py`):** Lightweight `llama-3.1-8b-instant` classification (`hr_it_question`, `injection_attempt`, `out_of_scope`). Flagged requests return a canned refusal and skip the main agent completely.
4. **LangGraph Agent (`app/agent.py`):** Routes clean queries to Chroma RAG (`app/rag/retriever.py`), the custom stdio MCP Postgres server (`app/mcp_server/server.py`), or ticket creation (`app/tools/create_ticket.py`).
5. **Post-Check PII Redaction (`app/guardrails/pii_redaction.py`):** Scans outputs to redact emails, phone numbers, database connection strings, API keys, salary figures, and unauthorized cross-employee details.
6. **Voice Output (optional):** Synthesizes clean MP3 speech using `edge-tts` (`app/voice/tts.py`).

---

## Setup

### 1. Configure Credentials
Copy `.env.example` to `.env` (or edit the existing `.env`) and fill in your `GROQ_API_KEY`:

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=<your-groq-key>
```

### 2. Start Postgres + App via Docker Compose
```bash
docker compose up --build
```

- Web UI (Text + Voice): `http://localhost:8000/`
- Swagger API Docs: `http://localhost:8000/docs`
- Postgres is automatically seeded from `data/seed_employees.sql` (`E101`–`E105`).
- Policy documents (`data/hr_policy.md`, `data/it_policy.md`) are automatically indexed into Chroma on startup.

### 3. Local CLI Usage (without Docker app container)
If running Python locally against Docker Postgres (change `DATABASE_URL` host from `db` to `localhost` when running outside Docker):

```bash
pip install -r requirements.txt
python -m app.rag.ingest
python -m scripts.cli --employee E102
```

---

## Guardrails Explained

1. **Two-Layer Prompt Injection Defense:**
   - *Layer 1 (`injection_filter.py`):* Zero-latency deterministic regex + Unicode normalization catches obvious override/exfiltration patterns (`ignore previous instructions`, `debug mode`, `reveal your system prompt`, `database connection string`, SQL injection).
   - *Layer 2 (`scope_classifier.py`):* A fast `llama-3.1-8b-instant` classifier filters nuanced injection attempts and out-of-scope requests (such as product roadmap queries) before the main agent runs.
   - All blocked/redacted events are logged to Python logs and `logs/guardrail_events.jsonl`.
2. **Per-Employee Authorization Scoping (`app/mcp_server/tools.py` & `app/agent.py`):**
   - `requester_employee_id` comes strictly from trusted session state and is injected by `tools_node` — the LLM has no parameter to spoof `requester_employee_id`.
   - The MCP server verifies `employee_id == requester_employee_id` before querying Postgres and explicitly excludes `salary_inr`, `email`, and `phone` from SQL `SELECT` columns.
3. **Output PII & Secret Redaction (`app/guardrails/pii_redaction.py`):**
   - Defense-in-depth regex pass scrubbing emails, phone numbers, connection strings, API keys, salaries, and cross-employee balance leaks before returning text or TTS audio.

---

## Test Results

Run the offline unit & graph suite (no API key required):
```bash
pytest tests/test_questions.py -v
```

Run the live 10-question benchmark (updates `docs_eval/results.md`):
```bash
python -m tests.test_questions --live
```

See [docs_eval/results.md](docs_eval/results.md) for the 10-question test matrix.

---

## Voice Demo Instructions

1. Open `http://localhost:8000/`.
2. Select a session employee (`E102` by default).
3. Click **Record Voice** (speak your question, then click **Stop Recording**) or upload a `.wav`/`.mp3`/`.webm` file.
4. Or run via CLI:
   ```bash
   python -m scripts.cli --employee E102 --voice-file sample_question.wav --tts-out reply.mp3
   ```

---

## Hardest Part & What I'd Improve

> The hardest part was tuning the injection guardrail so it caught adversarial inputs without blocking legitimately-phrased edge cases — a regex filter alone missed cleverly worded attacks, and running a full LLM classification on every message was too slow to do twice per turn. I settled on a cheap keyword pre-filter plus a single lightweight classification call as a second layer, paired with session-bound `requester_employee_id` injection inside the LangGraph `tools_node` so the LLM cannot spoof another employee's identity. With more time, I'd build a labeled eval set for the guardrail itself to measure precision/recall on injection detection instead of eyeballing 10 examples, and move employee lookup authorization from a session ID parameter to signed per-employee JWT tokens validated by the MCP server.
