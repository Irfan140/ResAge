# ResAge 1.0.0

Released December 20, 2026.

ResAge turns a research topic into a Markdown report. Review the proposed analyst panel, request revisions, then approve the interviews and web searches.

## Included in this release

- Parallel interviews with one Tavily search per turn and bounded retries for transient failures.
- Numbered references checked against the URLs retrieved for each interview. Invalid drafts get one repair attempt before the run pauses for a retry.
- SQLite checkpoints and offline export of completed reports.
- Live progress, cumulative token counts and estimated model costs.
- Opt-in LangSmith tracing for new installations.

## Getting started

Download and extract the source archive. With Python 3.12 and uv installed, run these commands in the extracted directory.

```bash
uv sync --locked
cp .env.example .env
```

Add OpenAI and Tavily keys to `.env`, then run a report.

```bash
uv run python main.py --topic "Urban cooling" --thread-id cooling --output report.md
```

To continue the same thread or export a completed report, run `uv run python main.py --resume cooling --output report.md`.

## Upgrade notes and limits

Existing environment files retain their tracing settings. Set `LANGSMITH_TRACING=false` to disable tracing. Completed reports retain their original text. Start a new thread for older runs already blocked by invalid saved memos.

Checkpoints store research content locally in plaintext. Citation checks verify URL membership and numbering. Review the sources for accuracy and support for individual claims. Model cost estimates exclude search fees.
