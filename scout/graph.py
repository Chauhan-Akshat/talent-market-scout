"""Graph wiring: nodes, the two conditional routing decisions, parallel analysis, checkpointer."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .analysis import analyze_batch, compute_stats_node, fan_out, prepare_batches
from .approval import approve_plan
from .brief import write_brief
from .nodes import (broaden, check_request, clarify, fetch_postings, plan_search,
                    route_after_check, route_after_fetch)
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)

    g.add_node("check_request", check_request)
    g.add_node("clarify", clarify)
    g.add_node("plan_search", plan_search)
    g.add_node("approve_plan", approve_plan)       # second pause (optional extra)
    g.add_node("fetch_postings", fetch_postings)
    g.add_node("broaden", broaden)
    g.add_node("prepare_batches", prepare_batches)
    g.add_node("analyze_batch", analyze_batch)
    g.add_node("compute_stats", compute_stats_node)
    g.add_node("write_brief", write_brief)

    g.add_edge(START, "check_request")

    # DECISION 1: is the request clear? If not, pause and ask.
    g.add_conditional_edges(
        "check_request", route_after_check,
        {"plan_search": "plan_search", "clarify": "clarify"},
    )
    g.add_edge("clarify", "check_request")

    g.add_edge("plan_search", "approve_plan")      # user approves or edits the plan
    g.add_edge("approve_plan", "fetch_postings")

    # DECISION 2: enough postings? If not, broaden and fetch again (max 2 retries).
    g.add_conditional_edges(
        "fetch_postings", route_after_fetch,
        {"analyze": "prepare_batches", "broaden": "broaden"},
    )
    g.add_edge("broaden", "fetch_postings")

    # Parallel analysis: fan_out returns one Send per batch -> analyze_batch runs in parallel.
    g.add_conditional_edges("prepare_batches", fan_out, ["analyze_batch"])
    g.add_edge("analyze_batch", "compute_stats")     # waits for ALL parallel batches
    g.add_edge("compute_stats", "write_brief")
    g.add_edge("write_brief", END)

    return g.compile(checkpointer=checkpointer or MemorySaver())