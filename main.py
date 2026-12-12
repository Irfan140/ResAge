"""CLI entrypoint for the LangGraph Research Assistant.

Examples:
    python main.py --topic "How autonomous AI agents are changing software teams" --max-analysts 3
    python main.py --topic "RAG in enterprise support" --max-analysts 2 --output report.md
    python main.py --graph create_analysts --topic "AI agents" --max-analysts 2
"""

import argparse
import sys

from langgraph.types import Command

from src.utils.config import MAX_ANALYSTS, MAX_NUM_TURNS, require_api_keys


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the LangGraph research assistant.")
    parser.add_argument("--topic", required=True, help="Research topic to investigate.")
    parser.add_argument("--max-analysts", type=int, default=MAX_ANALYSTS, help="Number of analyst personas to generate.")
    parser.add_argument(
        "--graph",
        choices=["deep_agent", "create_analysts"],
        default="deep_agent",
        help="Which graph to run (default: deep_agent).",
    )
    parser.add_argument("--max-turns", type=int, default=MAX_NUM_TURNS, help="Max interview turns per analyst.")
    parser.add_argument("--thread-id", default="research-cli-1", help="Thread ID for the graph run.")
    parser.add_argument("--output", default=None, help="Optional path to save the final Markdown report.")
    args = parser.parse_args(argv)
    if not args.topic.strip():
        parser.error("--topic cannot be blank")
    if args.max_analysts < 1:
        parser.error("--max-analysts must be positive")
    if args.graph == "deep_agent" and args.max_turns < 1:
        parser.error("--max-turns must be positive")
    return args


def _prompt_for_feedback(payload) -> str:
    """Show the generated analysts and ask the user to approve or revise."""
    analysts = payload.get("analysts", []) if isinstance(payload, dict) else []
    print(f"\n{payload.get('question', 'Review the analysts:')}\n")
    for i, analyst in enumerate(analysts, 1):
        data = analyst.model_dump() if hasattr(analyst, "model_dump") else analyst
        print(f"{i}. {data.get('name', 'Unknown')} — {data.get('role', '')}")
        print(f"   Affiliation: {data.get('affiliation', '')}")
        print(f"   {data.get('description', '')}\n")
    print(payload.get("instructions", ""))
    return input('Approve [Enter] or type feedback to regenerate analysts: ')


def _invoke_with_resume(graph, initial_state, config):
    """Run the graph, pausing for terminal input whenever it interrupts."""
    result = graph.invoke(initial_state, config=config)
    while isinstance(result, dict) and result.get("__interrupt__"):
        interrupt = result["__interrupt__"][0]
        payload = getattr(interrupt, "value", {}) or {}
        feedback = _prompt_for_feedback(payload)
        result = graph.invoke(Command(resume=feedback), config=config)
    return result


def _run_deep_agent(topic: str, max_analysts: int, max_turns: int, thread_id: str):
    from src.deep_agent import graph

    initial_state = {"topic": topic, "max_analysts": max_analysts, "max_num_turns": max_turns}
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": f"deep-agent-cli: {topic[:50]}",
        "tags": ["cli", "deep_agent"],
    }
    final_state = _invoke_with_resume(graph, initial_state, config)
    return final_state.get("final_report", "")


def _run_create_analysts(topic: str, max_analysts: int, thread_id: str):
    from src.agent import graph

    initial_state = {"topic": topic, "max_analysts": max_analysts}
    config = {
        "configurable": {"thread_id": thread_id},
        "run_name": f"create-analysts-cli: {topic[:50]}",
        "tags": ["cli", "create_analysts"],
    }
    final_state = _invoke_with_resume(graph, initial_state, config)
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
        require_api_keys(web_search=args.graph == "deep_agent")
        if args.graph == "create_analysts":
            report = _run_create_analysts(args.topic, args.max_analysts, args.thread_id)
        else:
            report = _run_deep_agent(args.topic, args.max_analysts, args.max_turns, args.thread_id)

        if args.output:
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
