"""Graph nodes (Steps 1-3) and the two routing functions."""
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from .llm import get_llm, structured_invoke
from .postings import count_relevant, dedupe
from .schemas import ClarityCheck, SearchPlan
from .state import ScoutState
from .tools import ADZUNA_COUNTRIES, search_jobs

MAX_CLARIFY_ROUNDS = 2   # how many times we are willing to ask the user
MAX_RETRIES = 2          # how many times we broaden the search (spec: at most 2)
MAX_TOOL_ROUNDS = 6      # safety cap on the model's tool-calling loop


# ======================================================================
# Steps 1-2: intake, clarity check, human-in-the-loop pause
# ======================================================================
CLARITY_SYSTEM = """You triage hiring requests for a job-market research agent.
Decide whether the ROLE and the LOCATION are specific enough to search real job postings.
- Ambiguous role example: 'Engineer' (software? civil? mechanical?). 'Data Analyst' is clear.
- Ambiguous location example: 'Springfield' (many states), or a vague region. A whole state
  such as 'Texas' is acceptable unless the user hinted at one city.
- Do NOT ask about optional details (seniority, remote, currency). Make a sensible assumption
  and list it in `assumptions`.
- Ask at most 3 short, targeted questions, only when needed.
- If earlier answers are provided, use them to refine the request.
- Always fill `request` with your best current interpretation."""


def check_request(state: ScoutState) -> dict:
    """Node: interpret the request and decide whether to ask the user anything."""
    rounds = state.get("clarify_rounds", 0)
    qa_text = "\n".join(f"Q: {x['question']}\nA: {x['answer']}" for x in state.get("qa_log", []))
    result: ClarityCheck = structured_invoke(ClarityCheck, [
        SystemMessage(CLARITY_SYSTEM),
        HumanMessage(f"Request: {state['raw_request']}\n\nClarifications so far:\n{qa_text or 'none'}"),
    ])
    # Only record assumptions from the pass that lets the run proceed, so they are not duplicated.
    assumption_notes = [f"Assumption: {a}" for a in dict.fromkeys(result.assumptions)]
    update: dict = {"request": result.request.model_dump()}
    questions = [q for q in result.questions if q.strip()][:3]
    if result.is_clear or not questions:
        update.update(is_clear=True, pending_questions=[], notes=assumption_notes)
    elif rounds >= MAX_CLARIFY_ROUNDS:
        # The user's answers stayed vague. Stop asking, continue, and say so in the brief.
        update.update(
            is_clear=True, pending_questions=[],
            notes=assumption_notes + [
                "Request remained ambiguous after clarification; proceeded with best interpretation."
            ],
        )
    else:
        update.update(is_clear=False, pending_questions=questions)
    return update


def route_after_check(state: ScoutState) -> str:
    """DECISION 1 (conditional edge): clear -> plan the search; unclear -> ask the user."""
    return "plan_search" if state["is_clear"] else "clarify"


def clarify(state: ScoutState) -> dict:
    """Node: the human-in-the-loop PAUSE.

    interrupt() stops the whole graph and hands the questions to the caller. When the caller
    resumes with Command(resume=answers), LangGraph re-runs this node from the top and
    interrupt() now RETURNS the answers. So keep everything before interrupt() side-effect free.
    """
    questions = state["pending_questions"]
    answers = interrupt({"questions": questions})
    if isinstance(answers, str):
        answers = [answers]
    pairs = []
    for i, q in enumerate(questions):
        a = answers[i].strip() if i < len(answers) and answers[i] else ""
        pairs.append({"question": q, "answer": a or "(no answer)"})
    return {"qa_log": pairs, "clarify_rounds": state.get("clarify_rounds", 0) + 1}


# ======================================================================
# Step 3: plan, fetch (tool calling), dedupe, broaden
# ======================================================================
def _clean_plan(plan: SearchPlan, request: dict) -> SearchPlan:
    """Enforce limits in code (the schema has no constraints, for provider compatibility)."""
    plan.title_variants = [t for t in plan.title_variants if t.strip()][:6] or [request["role"]]
    plan.max_days_old = max(1, min(plan.max_days_old, 365))
    plan.target_postings = max(10, min(plan.target_postings, 500))
    plan.country_code = (plan.country_code or request.get("country_code") or "us").lower()
    return plan


def plan_search(state: ScoutState) -> dict:
    """Node: turn the clear request into a concrete search plan."""
    plan: SearchPlan = structured_invoke(SearchPlan, [
        SystemMessage(
            "Draft a job-postings search plan: 2-4 realistic title variants, the location, "
            "the Adzuna country code, 30 days, about 100 postings, min_relevant 25."
        ),
        HumanMessage(json.dumps(state["request"])),
    ])
    plan = _clean_plan(plan, state["request"])
    return {"plan": plan.model_dump(), "retries": 0, "postings": []}


FETCH_SYSTEM = """You fetch job postings using the search_jobs tool.
Call it once per title variant in the plan (page 1). Use page 2 for a variant only if page 1
returned a full page (50) and the target is not yet reached. When the plan is covered, stop
calling tools and reply 'done'."""


def fetch_postings(state: ScoutState) -> dict:
    """Node: the MODEL decides which tool calls to make; we run them and collect the results."""
    plan = SearchPlan(**state["plan"])
    llm = get_llm().bind_tools([search_jobs])
    messages = [SystemMessage(FETCH_SYSTEM), HumanMessage(plan.model_dump_json())]
    found: list[dict] = []
    notes: list[str] = []
    for _ in range(MAX_TOOL_ROUNDS):
        try:
            ai = llm.invoke(messages)
        except Exception as e:  # model unavailable or rate limited: note it and continue
            notes.append(f"Fetch problem: the model call failed ({e}).")
            break
        messages.append(ai)
        if not ai.tool_calls:
            break
        for call in ai.tool_calls:
            tool_msg = search_jobs.invoke(call)       # a ToolMessage; .artifact = full postings
            messages.append(tool_msg)                 # the model only sees the short summary
            if str(tool_msg.content).startswith("ERROR"):
                notes.append(f"Fetch problem: {tool_msg.content}")
            found.extend(tool_msg.artifact or [])
    merged = dedupe(state.get("postings", []) + found)
    attempt = state.get("retries", 0) + 1
    notes.append(f"Fetch attempt {attempt}: {len(found)} postings returned, {len(merged)} unique in total.")
    return {
        "postings": merged,
        "relevant_count": count_relevant(merged, plan.title_variants),
        "notes": notes,
    }


def route_after_fetch(state: ScoutState) -> str:
    """DECISION 2 (conditional edge): enough postings -> analyse; too few -> broaden (max 2x)."""
    if state["plan"]["country_code"] not in ADZUNA_COUNTRIES:
        return "analyze"     # broadening cannot help: Adzuna has no data for this country
    enough = state["relevant_count"] >= state["plan"]["min_relevant"]
    if enough or state.get("retries", 0) >= MAX_RETRIES:
        return "analyze"
    return "broaden"


def broaden(state: ScoutState) -> dict:
    """Node: ask the model for a broader plan, then the graph loops back to fetch."""
    n = state.get("retries", 0) + 1
    try:
        plan: SearchPlan = structured_invoke(SearchPlan, [
            SystemMessage(
                "Too few relevant postings were found. Return a BROADER plan: add related title "
                "variants, double max_days_old (max 365). Keep the location and country_code unless "
                "the location is clearly too narrow."
            ),
            HumanMessage(json.dumps({"plan": state["plan"], "relevant_found": state["relevant_count"]})),
        ])
    except Exception as e:
        # Model unavailable: stop retrying and continue with what we have.
        return {
            "retries": MAX_RETRIES,
            "notes": [f"Could not broaden the search (model call failed: {e}). Continuing with current postings."],
        }
    plan = _clean_plan(plan, state["request"])
    return {
        "plan": plan.model_dump(),
        "retries": n,
        "notes": [
            f"Broadened search (retry {n}/{MAX_RETRIES}): titles={plan.title_variants}, "
            f"last {plan.max_days_old} days."
        ],
    }