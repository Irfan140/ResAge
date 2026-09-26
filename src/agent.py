from src.utils.states import GenerateAnalystsState
from src.utils.nodes import create_analysts, human_feedback, dummy
from src.utils.edges import should_continue
from src.utils.config import make_checkpointer
from langgraph.graph import START, END, StateGraph


# building our graph
builder = StateGraph(GenerateAnalystsState)

builder.add_node("create_analysts", create_analysts)
builder.add_node("human_feedback", human_feedback)
builder.add_node("dummy", dummy)

builder.add_edge(START, "create_analysts")
builder.add_edge("create_analysts", "human_feedback")
builder.add_conditional_edges("human_feedback", should_continue, ["create_analysts", "dummy"])
builder.add_edge("dummy", END)

# Note: no `interrupt_before` here — the `human_feedback` node already pauses
# via `interrupt()` with the analysts payload, so one pause is enough.
# A checkpointer is required for `interrupt()` to work.
graph = builder.compile(checkpointer=make_checkpointer())
