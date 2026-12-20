"""CLI entrypoint for the LangGraph Research Assistant.

Examples:
    python main.py --topic "How autonomous AI agents are changing software teams" --max-analysts 3
    python main.py --topic "RAG in enterprise support" --max-analysts 2 --output report.md
    python main.py --graph create_analysts --topic "AI agents" --max-analysts 2
"""

import argparse
import sys
import tomllib
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph.checkpoint.sqlite import SqliteSaver
from src.utils.usage import record_usage
from src.utils.progress import ProgressHandler

from langgraph.types import Command

from src.utils.config import MAX_ANALYSTS, MAX_NUM_TURNS, checkpoint_serializer, require_api_keys


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the ResAge research assistant.")
    with Path(__file__).with_name("pyproject.toml").open("rb") as metadata:
        version = tomllib.load(metadata)["project"]["version"]
    parser.add_argument("--version", action="version", version=f"ResAge {version}")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--resume", metavar="ID", help="Continue a saved thread for the selected graph.")
    action.add_argument("--topic", help="Research topic to investigate.")
    parser.add_argument("--max-analysts", type=int, default=MAX_ANALYSTS, help="Number of analyst personas to generate.")
    parser.add_argument(
        "--graph",
        choices=["deep_agent", "create_analysts"],
        default="deep_agent",
        help="Which graph to run (default: deep_agent).",
    )
    parser.add_argument("--max-turns", type=int, default=MAX_NUM_TURNS, help="Max interview turns per analyst.")
    parser.add_argument("--thread-id", help="Thread ID for the graph run.")
    parser.add_argument("--output", default=None, help="Optional path to save the final Markdown report.")
    args = parser.parse_args(argv)
    if args.resume is not None and (args.thread_id is not None or not args.resume.strip()):
        parser.error("--resume requires a saved ID and cannot be combined with --thread-id")
    if args.thread_id is not None and not args.thread_id.strip():
        parser.error("--thread-id cannot be blank")
    args.thread_id = args.resume or args.thread_id or uuid4().hex
    if args.topic is not None and not args.topic.strip():
        parser.error("--topic cannot be blank")
    if not args.resume and not 1 <= args.max_analysts <= 10:
        parser.error("--max-analysts must be between 1 and 10")
    if not args.resume and args.graph == "deep_agent" and not 1 <= args.max_turns <= 10:
        parser.error("--max-turns must be between 1 and 10")
    return args


def _prompt_for_feedback(payload) -> str:
    """Show the generated analysts and ask the user to approve or revise."""
    analysts = payload.get("analysts", []) if isinstance(payload, dict) else []
    print(f"\n{payload.get('question', 'Review the analysts:')}\n", file=sys.stderr)
    for i, analyst in enumerate(analysts, 1):
        data = analyst.model_dump() if hasattr(analyst, "model_dump") else analyst
        print(f"{i}. {data.get('name', 'Unknown')} — {data.get('role', '')}", file=sys.stderr)
        print(f"   Affiliation: {data.get('affiliation', '')}", file=sys.stderr)
        print(f"   {data.get('description', '')}\n", file=sys.stderr)
    print(payload.get("instructions", ""), file=sys.stderr)
    print("Approve [Enter] or type feedback to regenerate analysts: ", end="", file=sys.stderr, flush=True)
    return input()


def _invoke_with_resume(graph, initial_state, config):
    """Run the graph, pausing for terminal input whenever it interrupts."""
    result = graph.invoke(initial_state, config=config)
    while isinstance(result, dict) and result.get("__interrupt__"):
        interrupt = result["__interrupt__"][0]
        payload = getattr(interrupt, "value", {}) or {}
        feedback = _prompt_for_feedback(payload)
        result = graph.invoke(Command(resume=feedback), config=config)
    return result


def _database_path():
    return Path(os.getenv("RESAGE_DB", ".resage/checkpoints.sqlite3")).expanduser().resolve()


def _check_output(output):
    target = Path(output).resolve()
    db = _database_path()
    for suffix in ("", "-wal", "-shm", "-journal"):
        protected = Path(str(db) + suffix)
        if target == protected or (target.exists() and protected.exists() and target.samefile(protected)):
            raise ValueError("Choose an output path separate from the checkpoint database.")


def _run_graph(builder, name, initial_state, thread_id):
    path = _database_path()
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    config = {
        "configurable": {"thread_id": f"{name}:{thread_id}"},
        "tags": ["cli", name],
    }
    with closing(sqlite3.connect(path, check_same_thread=False)) as connection:
        saver = SqliteSaver(connection, serde=checkpoint_serializer())
        graph = builder.compile(checkpointer=saver)
        snapshot = graph.get_state(config)
        if initial_state["topic"] is None:
            if not snapshot.created_at:
                raise ValueError(f"No saved {name} run for {thread_id}.")
            if not snapshot.next:
                return snapshot.values
            require_api_keys(web_search=name == "deep_agent")
            topic = snapshot.values.get("topic", "resume")
            initial_state = None
            if snapshot.interrupts:
                feedback = _prompt_for_feedback(snapshot.interrupts[0].value)
                initial_state = Command(resume=feedback)
        else:
            if snapshot.created_at:
                raise ValueError(f"Thread already exists. Use --resume {thread_id} or a new ID.")
            topic = initial_state["topic"]
        config["run_name"] = f"{name.replace('_', '-')}-cli: {topic[:50]}"
        print(f"Thread ID: {thread_id}", file=sys.stderr)
        usage = UsageMetadataCallbackHandler()
        config["callbacks"] = [usage, ProgressHandler()]
        try:
            return _invoke_with_resume(graph, initial_state, config)
        finally:
            summary = record_usage(connection, config["configurable"]["thread_id"], usage.usage_metadata)
            if summary:
                print(summary, file=sys.stderr)


def _run_deep_agent(topic, max_analysts, max_turns, thread_id):
    from src.deep_agent import builder

    state = {"topic": topic, "max_analysts": max_analysts, "max_num_turns": max_turns}
    return _run_graph(builder, "deep_agent", state, thread_id)["final_report"]


def _run_create_analysts(topic, max_analysts, thread_id):
    from src.agent import builder

    state = {"topic": topic, "max_analysts": max_analysts}
    final_state = _run_graph(builder, "create_analysts", state, thread_id)
    analysts = final_state.get("analysts", [])
    lines = ["# Analysts", ""]
    for i, analyst in enumerate(analysts, 1):
        data = analyst.model_dump() if hasattr(analyst, "model_dump") else analyst
        lines.append(f"## {i}. {data.get('name', 'Unknown')}")
        lines.append(f"- Role: {data.get('role', '')}")
        lines.append(f"- Affiliation: {data.get('affiliation', '')}")
        lines.append(f"- Description: {data.get('description', '')}")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    args = _parse_args(argv)

    try:
        if args.output:
            _check_output(args.output)
        if not args.resume:
            require_api_keys(web_search=args.graph == "deep_agent")
        if args.graph == "create_analysts":
            report = _run_create_analysts(args.topic, args.max_analysts, args.thread_id)
        else:
            report = _run_deep_agent(args.topic, args.max_analysts, args.max_turns, args.thread_id)

        if args.output:
            _check_output(args.output)
            with open(args.output, "w", encoding="utf-8") as fh:
                fh.write(report)
            print(f"Report saved to {args.output}")
        else:
            print(report)

    except (KeyboardInterrupt, EOFError):
        print("\nRun interrupted.", file=sys.stderr)
        return 130
    except Exception as exc:
        from openai import OpenAIError

        if isinstance(exc, OpenAIError):
            print(f"OpenAI request failed ({type(exc).__name__}).", file=sys.stderr)
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
