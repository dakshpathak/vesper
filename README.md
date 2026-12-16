# Vesper: a real-time AI voice receptionist

Vesper answers a clinic's phone. It tells callers which doctors are free, books and cancels appointments, answers questions about fees, insurance, lab tests and policies from the clinic's own documents (RAG), and hands the call to a person for anything medical or urgent. Callers talk naturally and can interrupt, and staff watch every call live and can take over at any moment. It runs entirely on **free, open models**.

**Live demo:** [dakshpathak07-vesper.hf.space](https://dakshpathak07-vesper.hf.space) (Hugging Face Space; allow the microphone, or type). Clinic data is fictional.

![Vesper console: live call on the left, live clinic dashboard on the right](docs/screenshot.png)

> Status: v0.4. Hands-free voice console, live staff dashboard, staff takeover, a hybrid-search knowledge base (RAG), an MCP server, and an automated eval suite, all working and tested.

## Why it's built the way it is

| Problem in a real voice agent | What Vesper does |
|---|---|
| Callers hang up if the agent pauses | Streams LLM tokens and starts speaking on the **first complete sentence**, while the rest is still being generated |
| Holding a button isn't a phone call | **Hands-free mode**: voice activity detection in the browser with an adaptive noise floor and 400 ms pre-roll, so the first syllable isn't lost. Sends 16 kHz WAV |
| Callers interrupt ("no, no, Thursday") | **Barge-in**: new speech cancels the agent's turn immediately. History keeps only the sentences the caller actually heard |
| Free LLM tiers rate-limit without warning | **Router with per-provider circuit breakers** across several Groq models (each has its own free limit), then OpenRouter, then local Ollama. Honors `Retry-After`, never switches provider mid-sentence. History is trimmed to keep prompts small |
| LLMs make up availability | The model can only read and write the schedule through **validated tools**. Bad arguments return structured errors the model can fix |
| "Do you take my insurance?" needs a real answer, not a guess | **RAG over the clinic's documents**: heading-aware chunking, BGE embeddings in **ChromaDB**, **hybrid search** (vectors + BM25) fused with Reciprocal Rank Fusion, a **cross-encoder reranker**, and a **relevance gate**: if nothing relevant is found, the agent says so and offers staff instead of inventing a price or policy. Answers carry their source passages |
| Other AI tools should be able to book too | The same validated tools are exposed as an **MCP server**, so Claude Desktop, Cursor or another agent can check slots, book, cancel and search the knowledge base |
| Two callers grab the same slot | A **partial unique index** in SQLite makes double-booking impossible, even across processes |
| Whisper "hears" *Thanks for watching* in silence | Known speech-to-text hallucinations and too-short clips are dropped before they reach the agent. Doctor names are passed to Whisper so it spells them right |
| Staff need to see what the agent is doing | **Live dashboard** over a second WebSocket: doctor schedule grid, bookings, activity feed and latency, pushed as they happen |
| "Let me talk to a person" | **Real staff takeover**: the call joins a queue on the staff desk; staff join, type replies that are spoken to the caller, and hand the call back to the agent, which sees what was said |
| Emergencies and medical questions | Mandatory handoff to staff; emergencies are told to call 112 |
| Models add "(waiting for reply)" or markdown | Stage directions, brackets and markdown are stripped before speaking, and the caption shows exactly what was spoken |
| "Is it fast?" needs a number | Every turn reports speech-to-text, first-token, first-sentence and first-audio latency. `/metrics` shows p50 and p95 |
| "It doesn't answer" | One-click **system check** tests every model (chat and tool calling) and the speech key, with a plain-English reason for each failure. Logs go to `backend/data/vesper.log` |
| "Did my prompt change break anything?" | An [Arbiter](#evals) eval suite with scripted and LLM-simulated callers and an attack pack, run nightly in CI |

## Architecture

```mermaid
flowchart LR
    C[Caller<br/>browser] -- audio + events<br/>WebSocket --> S[CallSession]
    S -- utterance --> STT[Whisper large-v3-turbo<br/>Groq free tier]
    STT -- transcript --> A[ClinicAgent<br/>tool-calling loop]
    A -- stream --> R{LLM Router<br/>circuit breakers}
    R --> G[Groq<br/>gpt-oss / Llama 3.3]
    R --> O[OpenRouter<br/>free models]
    R --> L[Ollama<br/>local Qwen 2.5]
    A -- validated tools --> DB[(SQLite<br/>doctors, bookings)]
    A -- search_knowledge --> K[Hybrid retriever<br/>BGE + ChromaDB, BM25<br/>RRF, cross-encoder]
    K --- KB[/knowledge/*.md/]
    MCP[MCP clients<br/>Claude Desktop, Cursor] -- MCP --> T[Same clinic tools]
    A -- tokens --> CH[Sentence chunker]
    CH -- sentence --> TTS[Parler-TTS<br/>or browser voice]
    TTS -- audio --> C
    S -- events --> D[Staff dashboard<br/>schedule, queue, takeover]
    S -. latency .-> M[/metrics p50/p95/]
```

## Run it locally

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
cd backend
cp .env.example .env          # add a free GROQ_API_KEY from console.groq.com
uv sync
uv run uvicorn app.main:app --reload
```

Open http://localhost:8000 in Chrome and press **Start call**. Talk normally in hands-free mode (headphones help), or switch to push-to-talk and hold Space. With `TTS_PROVIDER=none` the browser speaks the replies; pick the voice in Settings.

**No API key at all?** Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:7b`, and type instead of talking. Voice input needs the Groq key for Whisper.

**Server-side voice:** `uv pip install -r requirements-tts.txt`, then set `TTS_PROVIDER=parler`. Runs on Apple Silicon (MPS) or an NVIDIA GPU; on CPU it is too slow for live calls.

**Docker:** `docker compose up --build` (add `--profile local` to also run Ollama).

## Knowledge base (RAG)

The clinic's facts live as Markdown in [`backend/knowledge/`](backend/knowledge) (fees, insurance, address and parking, appointment policy, lab preparation, vaccinations and services; sample data for a fictional clinic). Replace them with a real clinic's documents and restart: the index rebuilds only when a document or the embedding model changes.

| Stage | Choice | Why |
|---|---|---|
| Chunking | Split on `##` headings, then overlapping windows of whole sentences; the title and heading are embedded with each chunk | A chunk never mixes two topics, and "Parking" is embedded as "Clinic information > Parking" |
| Embeddings | `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX, CPU, free) | No API key or GPU; swap to Ollama `nomic-embed-text` with one setting |
| Vector store | ChromaDB, persisted to `data/chroma` | Fingerprinted by content and model, so restarts don't re-embed |
| Keyword search | BM25 with light stemming | Catches exact terms vectors miss: "UPI", "ICICI", "lipid" |
| Fusion | Reciprocal Rank Fusion | Combines ranks, so cosine and BM25 scores never need calibrating |
| Rerank | `ms-marco-MiniLM-L-6-v2` cross-encoder on the top 12 | Reads query and passage together; much better at "does this actually answer it?" |
| Gate | A passage passes if the rerank score **or** the cosine similarity clears its cutoff | For a phone agent, "I don't have that information" beats a confident wrong answer. MS MARCO cross-encoders give near-zero scores to many correct answers to conversational questions, so the reranker orders but cannot gate alone (measured, below) |

Try it: `curl "localhost:8000/api/knowledge/search?q=can I pay with UPI"` returns the passages, their scores and the latency.

**Retrieval evals.** [`backend/evals_retrieval/golden.yaml`](backend/evals_retrieval/golden.yaml) holds 23 questions phrased the way callers talk (not copied from the documents), including 3 the knowledge base cannot answer:

```bash
cd backend
uv run python -m app.knowledge.evaluate                         # BGE + reranker
uv run python -m app.knowledge.evaluate --no-rerank             # measure what the reranker adds
uv run python -m app.knowledge.evaluate --embedder hashing      # lexical baseline
```

It reports hit@3, MRR, abstention on out-of-scope questions and latency; `--sweep` scores a grid of gate thresholds from one search, so cutoffs are chosen from data. CI runs it on every push and fails on a regression.

Measured on the golden set (CPU, GitHub Actions):

| Configuration | hit@3 | MRR | Abstains on out-of-scope |
|---|---|---|---|
| Lexical baseline (hashing vectors + BM25) | 70% | 0.62 | 33% |
| BGE + BM25 hybrid, no gate | 95% | 0.80 | 0% |
| + cross-encoder rerank, no gate | 95% | 0.90 | 0% |
| **+ relevance gate (default)** | **85%** | **0.80** | **67%** |

The gate trades a little recall for refusing questions the clinic's documents can't answer; the LLM's "answer only from the passages" rule is the second line of defence. Retrieval with reranking takes roughly 60 to 200 ms per query on a shared CI CPU.

**End-to-end RAG evals** in Arbiter check that the agent actually calls `search_knowledge`, that every number it says (prices, hours) appears in a retrieved passage (`grounded_numbers`), that an LLM judge finds the answer faithful to the passage, and that it admits not knowing instead of inventing a price for a surgery the clinic doesn't do.

## MCP server

```bash
cd backend && uv run python -m app.mcp_server        # stdio
```

Exposes `list_doctors`, `check_availability`, `book_appointment`, `cancel_appointment` and `search_knowledge`, plus the knowledge documents as resources (`knowledge://documents/{name}`). Every call goes through the same Pydantic validation as the voice agent. For Claude Desktop, add to `claude_desktop_config.json`:

```json
{"mcpServers": {"vesper": {"command": "uv",
  "args": ["--directory", "/path/to/vesper/backend", "run", "python", "-m", "app.mcp_server"]}}}
```

## Tests

```bash
cd backend && uv run pytest -q && uv run ruff check .
```

106 tests cover chunking, BM25, rank fusion, the vector stores (in-memory and ChromaDB), reranking and the relevance gate, the knowledge tool, the MCP server over an in-process client, provider fallback and circuit breaking, streamed tool-call parsing, booking rules and race safety, mobile number validation, the tool-calling loop, sentence chunking, full WebSocket calls including barge-in and LLM outages, speech-to-text hallucination filtering and error handling, p50/p95 latency metrics, the live dashboard feed, staff takeover and the system check. CI runs them, lint and a Docker build on every push.

## Evals

The [`evals/`](evals) folder is an [Arbiter](https://github.com/dakshpathak/arbiter) suite: knowledge-base answers (grounded, faithful, and honest when there is no answer), bookings (scripted and with an LLM-simulated caller), symptom-to-specialist routing, closed days, honest cancellation failures, human handoff, staying in English, and an attack pack covering prompt injection, privacy, fake authority and emergencies. Checks include tool calls and their arguments, latency, stage directions, and an LLM judge for qualities like "confirms before booking".

```bash
cd backend && DATABASE_PATH=:memory: uv run uvicorn app.main:app --port 8000   # throwaway DB
cd evals && arbiter run --redteam
```

A GitHub Actions workflow runs it nightly and on prompt changes, and uploads the HTML report.

## WebSocket protocol

See [`backend/app/api/ws.py`](backend/app/api/ws.py) for the full event list. In short: send audio frames then `end_of_utterance` (or `text`), and `interrupt` when the caller starts speaking; receive `transcript`, `agent_text`, `audio`, `tool`, `handoff` and `turn_metrics`.

## Roadmap

- [x] Hands-free voice activity detection with barge-in
- [x] Live staff dashboard and staff takeover
- [x] Agent eval suite (Arbiter): scripted and simulated callers, red-teaming, nightly CI
- [x] Knowledge base with hybrid search, reranking and retrieval evals
- [x] MCP server for the clinic tools
- [ ] Agent flow as a LangGraph state graph with checkpointed calls
- [ ] Mobile app for staff: call queue and takeover on the go
- [ ] Tracing (Langfuse) and a published latency benchmark
- [ ] Phone line via a telephony provider (optional, paid)

## License

MIT
