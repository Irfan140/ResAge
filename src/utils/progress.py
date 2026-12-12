"""Live CLI stage updates for the parent graph and parallel interviews."""
from langchain_core.callbacks import BaseCallbackHandler
from rich.console import Console


_STAGES = {
    "create_analysts": "Generating analysts",
    "ask_question": "Preparing question",
    "search_web": "Searching the web",
    "answer_question": "Answering question",
    "write_section": "Writing memo",
    "write_report": "Writing report",
    "write_introduction": "Writing introduction",
    "write_conclusion": "Writing conclusion",
    "finalize_report": "Assembling report",
}


class ProgressHandler(BaseCallbackHandler):
    def __init__(self):
        self.console = Console(stderr=True, markup=False, highlight=False)

    def on_chain_start(self, serialized, inputs, *, name=None, metadata=None, **kwargs):
        if name not in _STAGES or (metadata or {}).get("langgraph_node") != name:
            return
        analyst = inputs.get("analyst") if isinstance(inputs, dict) else None
        label = analyst.get("name") if isinstance(analyst, dict) else getattr(analyst, "name", None)
        prefix = f"{label} · " if label else ""
        self.console.print(f"› {prefix}{_STAGES[name]}…", style="cyan")
