# ResAge

> A CLI-based multi-agent research assistant. Give it a topic — it assembles a panel of analyst personas, interviews experts with web-grounded research, and synthesizes everything into a cited Markdown report.

[![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Orchestration-1C3C3C)](https://www.langchain.com/langgraph)
[![LangChain](https://img.shields.io/badge/LangChain-LLM%20Workflows-1C3C3C)](https://www.langchain.com/)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o-412991?logo=openai&logoColor=white)](https://platform.openai.com/)
[![Tavily](https://img.shields.io/badge/Tavily-Web%20Search-0EA5E9)](https://www.tavily.com/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-FF5A5A)](https://smith.langchain.com/)
[![uv](https://img.shields.io/badge/uv-Package%20Manager-DE5FE9)](https://docs.astral.sh/uv/)

---

## What Is This?

ResAge (Research Agent) runs an analyst-interview research workflow end to end from your terminal:

1. **Generates analyst personas** (named `Agent 1`, `Agent 2`, …) tailored to your topic, using structured LLM output.
2. **Pauses for your approval** — approve the panel or send feedback to regenerate it.
3. **Runs parallel interviews** — each analyst questions an expert, retrieves web context via Tavily, and writes a memo section.
4. **Synthesizes a final report** — body, introduction, conclusion, and consolidated sources in Markdown.

Everything is orchestrated as explicit LangGraph state machines, with optional LangSmith tracing.

---

## Features

- **Analyst generation** — configurable persona count, Pydantic-validated (`Analyst` / `Perspectives`), generic `Agent N` naming with descriptions rewritten to match.
- **Human-in-the-loop** — terminal approval gate before any expensive retrieval happens.
- **Parallel interviews** — one interview subgraph per analyst, fanned out with the `Send` API.
- **Grounded answers** — one Tavily search per interview turn; expert answers cite sources.
- **Map-reduce reporting** — per-analyst sections reduced into body, intro, conclusion, and final assembly.
- **LangSmith tracing** — when enabled, each CLI run appears in your dashboard with a topic-based run name and tags.
- **Zero-config checkpointing** — the CLI saves progress in SQLite across restarts.

---

## How It Works

```text
Research topic
  -> create_analysts            (LLM generates Agent 1..N personas)
  -> human_feedback             (YOU approve, or send feedback to regenerate)
  -> conduct_interview x N      (parallel, one subgraph per analyst)
       -> ask_question
       -> search_web                 (Tavily retrieval)
       -> answer_question       (expert answers using only retrieved context)
       -> repeat until max turns, then save_interview -> write_section
  -> write_report               (consolidated body)
  -> write_introduction + write_conclusion   (parallel)
  -> finalize_report            (assembled Markdown with sources)
```

| Graph | Entry point | Purpose |
|---|---|---|
| `deep_agent` | `src/deep_agent.py:graph` | Full workflow: analysts → interviews → report |
| `create_analysts` | `src/agent.py:graph` | Persona generation + approval only |
| interview subgraph | `src/answering_questions.py:question_answer_graph` | Single-analyst interview loop (used internally via `Send`) |

---

## Project Structure

```text
ResAge/
|
+-- main.py                 CLI entrypoint (run graphs, approve analysts, save reports)
+-- pyproject.toml          Dependencies (uv)
+-- uv.lock
+-- README.md
+-- .env.example            Committed template — copy to .env / .env.development
+-- .env.development        Gitignored local dev values
+-- src/
|   +-- agent.py                Analyst-generation graph
|   +-- answering_questions.py  Interview subgraph
|   +-- deep_agent.py           Full research graph
|   +-- __init__.py
|   `-- utils/
|       +-- config.py       Env loading, tunable settings, checkpointer factory
|       +-- nodes.py        All graph nodes (analysts, interview, search, reports)
|       +-- edges.py        Routing logic + parallel interview fan-out
|       +-- states.py       TypedDict / message-state definitions
|       +-- objects.py      Pydantic models (Analyst, Perspectives)
|       +-- prompts.py      Prompt templates
|       +-- models.py       Chat model initialization
|       `-- __init__.py
```

---

## Getting Started

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.12+ | Per `pyproject.toml` |
| `uv` | `pip install uv` if missing |
| OpenAI API key | Powers all LLM calls |
| Tavily API key | Powers web search |
| LangSmith API key | Optional, for tracing |

### 1. Install dependencies

```bash
uv sync --locked
```

### 2. Configure environment variables

```bash
cp .env.example .env
```

Fill in your keys (`.env` and `.env.development` are gitignored — only `.env.example` is committed):

```env
OPENAI_API_KEY=your_openai_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here

# Optional tuning (defaults shown)
OPENAI_MODEL=gpt-4o
MODEL_TEMPERATURE=0
TAVILY_MAX_RESULTS=3
MAX_NUM_TURNS=2
MAX_ANALYSTS=3

# Optional: LangSmith tracing
LANGSMITH_TRACING=false
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key_here
LANGSMITH_PROJECT=ResAge
```

### 3. Run

```bash
# Full research report, saved to a file
uv run python main.py --topic "How autonomous AI agents are changing software teams" --max-analysts 3 --output report.md

# Print the report to the terminal instead
uv run python main.py --topic "RAG in enterprise support" --max-analysts 2

# Only generate the analyst panel (no research run)
uv run python main.py --graph create_analysts --topic "AI agents" --max-analysts 2
```

Mid-run the app pauses and shows the panel:

```text
Are these analysts okay?

1. Agent 1 — Cybersecurity Analyst
   ...
Approve [Enter] or type feedback to regenerate analysts:
```

Press **Enter** to approve, or type feedback (e.g. `add a legal perspective`) to regenerate.

---

## Resume a run

Live stage updates, analyst prompts, and usage summaries go to stderr. Redirect stdout to capture just the Markdown report.

The CLI prints a thread ID when starting. Give it a memorable ID or use the generated one.

```bash
uv run python main.py --topic "Urban cooling" --thread-id cooling
uv run python main.py --resume cooling --output report.md
```

Use the same working directory and graph, including `--graph create_analysts` for analyst-only runs. Completed threads return their saved output without API keys. An interrupted step may repeat API calls. Run only one process per thread at a time.

Checkpoints include research content in plaintext. Keep `.resage/checkpoints.sqlite3` private or set `RESAGE_DB` to a trusted local path. The Python graph exports use in-memory storage by default.

## CLI Reference

| Flag | Required | Default | Description |
|---|---|---|---|
| `--version` | No | — | Show the installed ResAge version |
| `--topic` | New runs | — | Research topic to investigate |
| `--max-analysts` | No | `3` | Number of analyst personas (1–10) |
| `--graph` | No | `deep_agent` | `deep_agent` (full report) or `create_analysts` (personas only) |
| `--max-turns` | No | `2` | Max interview turns per analyst (1–10) |
| `--thread-id` | No | Generated UUID | Checkpoint thread for the run |
| `--resume ID` | Saved runs | — | Resume a thread using its original graph and saved settings |
| `--output` | No | — | Save the final Markdown report to this path |

---

## Environment Variables

| Variable | Required | Purpose |
|---|---:|---|
| `OPENAI_API_KEY` | Yes | Authenticates the chat model |
| `TAVILY_API_KEY` | Full reports only | Authenticates web search |
| `OPENAI_MODEL` | No | Chat model name (default: `gpt-4o`) |
| `MODEL_TEMPERATURE` | No | Model temperature (default: `0`) |
| `TAVILY_MAX_RESULTS` | No | Results per search (default: `3`) |
| `MAX_NUM_TURNS` | No | Default interview turns (default: `2`) |
| `MAX_ANALYSTS` | No | Default analyst count for the CLI (default: `3`) |
| `LANGSMITH_TRACING` | No | Set `true` to trace runs |
| `LANGSMITH_API_KEY` | No | LangSmith API key |
| `LANGSMITH_PROJECT` | No | Dashboard project name |
| `LANGSMITH_ENDPOINT` | No | Override for self-hosted LangSmith |

Load order: process environment → `.env` → `.env.development` (first set wins).

---

## Tracing

Tracing is off by default. Set `LANGSMITH_TRACING=true` and supply a LangSmith key to send prompts, retrieved content, and model outputs to LangSmith. CLI runs show up under your project named e.g. `deep-agent-cli: <topic>` with `cli` / `deep_agent` tags. Checkpoint serialization is pre-registered for project types, so interrupt/resume round-trips stay warning-free now and under future strict mode.

---

## Tech Stack

| Layer | Tool | Role |
|---|---|---|
| Language | Python 3.12+ | Runtime |
| Orchestration | LangGraph | Graphs, interrupts, `Send` fan-out, checkpointing |
| LLM framework | LangChain | Messages, structured output |
| LLM provider | OpenAI | Personas, interviews, report writing |
| Web research | Tavily | Retrieval-grounded answers |
| Observability | LangSmith | Run tracing |
| Config | python-dotenv | `.env` / `.env.development` loading |
| Packaging | uv | Dependencies, lockfile, execution |

---

## Limitations

- New runs check memo URLs against each interview’s retrieved sources. Verify that the sources support the claims. Invalid citations trigger one rewrite. If that fails, resume the thread to retry the draft.
- Tavily uses a five-second connection timeout and a 30-second read timeout per attempt. Transient failures get up to two retries.

- Analyst generation requires an OpenAI key. Full reports also require a Tavily key and make multiple API calls.
- Report quality depends on topic specificity and Tavily result quality.
- Analyst personas are generic (`Agent 1…N`) by design — depth comes from roles/descriptions, not names.
- Generated reports are research drafts — review before business, academic, legal, medical, or financial use.

---

## Future Improvements

- Persisted run history and report library.
- Streamlit or FastAPI interface for non-technical users.

---

## Security Notes

- Never commit `.env`, `.env.development`, or real API keys.
- Rotate keys immediately if accidentally pushed to a public repo.

---

## License

MIT. Use it, extend it, and build on it.

## Token usage and cost

The CLI records reported input and output tokens in SQLite and prints cumulative estimates to stderr at the end of each session, including graceful interruptions. Estimates exclude Tavily and calls without usage metadata. A hard stop can lose the current session's usage.

Default text rates follow [OpenAI's GPT-4o pricing](https://developers.openai.com/api/docs/models/gpt-4o). For other models, set `INPUT_USD_PER_MILLION` and `OUTPUT_USD_PER_MILLION`. The optional `CACHED_INPUT_USD_PER_MILLION` defaults to the standard input rate for custom models. Unpriced calls make the total cost unavailable.

## Tests

Run `uv sync --locked` and `uv run --no-sync python -m unittest discover -v`. GitHub Actions runs the offline tests and checks CLI startup on pushes and pull requests. Tests use temporary databases and mocked providers. They require no API keys.
