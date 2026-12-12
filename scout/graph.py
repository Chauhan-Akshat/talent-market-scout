"""Graph wiring: nodes, the two conditional routing decisions, and the checkpointer."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .analysis import analyze
from .brief import write_brief
from .nodes import (broaden, check_request, clarify, fetch_postings, plan_search,
                    route_after_check, route_after_fetch)
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("check_request", check_request)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("broaden", broaden)
    g.add_node("analyze", analyze)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "check_request")

    # DECISION 1: is the request clear? If not, pause and ask.
    g.add_conditional_edges(
        "check_request", route_after_check,
        {"plan_search": "plan_search", "clarify": "clarify"},
    )
    g.add_edge("clarify", "check_request")   # re-check with the answers (capped at 2 rounds)

    g.add_edge("plan_search", "fetch_postings")

    # DECISION 2: enough postings? If not, broaden and fetch again (max 2 retries).
    g.add_conditional_edges(
        "fetch_postings", route_after_fetch,
        {"analyze": "analyze", "broaden": "broaden"},
    )
    g.add_edge("broaden", "fetch_postings")

    g.add_edge("analyze", "write_brief")
    g.add_edge("write_brief", END)

    # MemorySaver keeps checkpoints in RAM; a paused run resumes on the same thread_id.
    return g.compile(checkpointer=checkpointer or MemorySaver())