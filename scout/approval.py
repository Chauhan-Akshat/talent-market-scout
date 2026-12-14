"""Optional second human-in-the-loop pause: the user approves or edits the search plan.

Off by default so that a clear request goes straight through (as the spec describes).
Turn it on by setting APPROVE_PLAN=1 in your .env file."""
import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .llm import structured_invoke
from .nodes import _clean_plan
from .schemas import SearchPlan
from .state import ScoutState

APPROVE_WORDS = {"", "y", "yes", "ok", "okay", "approve", "approved", "go", "looks good"}


def approve_plan(state: ScoutState) -> dict:
    """Node: show the plan, wait for the user, optionally revise it once.

    Same rule as clarify(): interrupt() makes LangGraph re-run this node on resume, so nothing
    with side effects (like the LLM call) may come BEFORE interrupt().
    """
    if os.getenv("APPROVE_PLAN", "0") != "1":      # off by default: a clear request runs straight through
        return {"plan_approved": True}
    reply = interrupt({"plan": state["plan"]})
    text = reply.strip() if isinstance(reply, str) else ""
    if text.lower() in APPROVE_WORDS:
        return {"plan_approved": True, "notes": ["Search plan approved by the user."]}
    try:
        revised: SearchPlan = structured_invoke(SearchPlan, [
            SystemMessage("Revise the search plan according to the user's instruction. "
                          "Keep country_code a valid lowercase Adzuna code."),
            HumanMessage(json.dumps({"plan": state["plan"], "instruction": text})),
        ])
        revised = _clean_plan(revised, state["request"])
        return {"plan": revised.model_dump(), "plan_approved": True,
                "notes": [f"User edited the search plan: '{text}'."]}
    except Exception as e:
        return {"plan_approved": True,
                "notes": [f"Could not apply the user's plan edit ('{text}'): {e}. Original plan used."]}