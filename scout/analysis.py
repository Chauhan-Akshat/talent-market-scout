"""Step 4: analyse the postings.

Flow:  prepare_batches -> (parallel) analyze_batch x N -> compute_stats_node
- prepare_batches splits postings into batches.
- fan_out uses LangGraph's Send API to run one analyze_batch per batch IN PARALLEL.
- Each analyze_batch asks the LLM to extract structured facts per posting.
- Results are merged automatically because `extractions` has an append reducer.
- compute_stats_node does all counting in Python (see stats.py).
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from .brief_schemas import BatchExtraction
from .llm import structured_invoke
from .state import ScoutState
from .stats import CURRENCY_BY_COUNTRY, compute_stats

BATCH_SIZE = 25        # postings per LLM call (per-posting output length is the real limit)
MAX_ANALYSED = 300     # cost cap: analyse at most this many (the most recent ones)
DESC_CHARS = 600       # characters of each description sent to the LLM

EXTRACT_SYSTEM = """You extract structured facts from job postings for market analysis.
For EACH posting in the input list return one item:
- id: copy the posting id exactly.
- is_relevant: true only if the posting is really for the TARGET ROLE (or a close variant).
  Unrelated jobs, recruiters' spam and different professions are false.
- skills: concrete skills/tools/technologies explicitly mentioned (e.g. SQL, Python, Tableau,
  Docker). Use the standard full name (PostgreSQL, not Postgres). No soft-skill fluff, no
  duplicates. Only things a candidate would list on a resume as a skill, tool, technology or
  method. EXCLUDE industry/domain terms, payment methods or products the employer sells (for
  example UPI, banking, insurance), and company names. Empty list if none are mentioned.
- salary_in_text: only if the description itself states pay; give low/high, period
  (hour/month/year) and the ISO currency code. Otherwise null. Never guess a salary.
Return exactly one item per input posting."""


def prepare_batches(state: ScoutState) -> dict:
    postings = sorted(state.get("postings", []), key=lambda p: p.get("created") or "", reverse=True)
    notes = []
    if len(postings) > MAX_ANALYSED:
        notes.append(f"Large result set: analysing the {MAX_ANALYSED} most recent of {len(postings)} postings.")
        postings = postings[:MAX_ANALYSED]
    batches = [postings[i:i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]
    notes.append(f"Analysing {len(postings)} postings in {len(batches)} batch(es) of up to {BATCH_SIZE}.")
    return {"batches": batches, "notes": notes}


def fan_out(state: ScoutState) -> list[Send]:
    """Conditional edge that launches one parallel analyze_batch per batch."""
    role = state["request"]["role"]
    currency = CURRENCY_BY_COUNTRY.get(state["plan"]["country_code"], "UNKNOWN")
    batches = state.get("batches") or [[]]      # always at least one branch (empty = no-op)
    return [Send("analyze_batch", {"batch": b, "role": role, "currency": currency}) for b in batches]


def analyze_batch(payload: dict) -> dict:
    """Runs once per batch. `payload` is the dict given to Send (NOT the full graph state)."""
    batch = payload["batch"]
    if not batch:
        return {"extractions": []}
    items = [
        {"id": p["id"], "title": p["title"], "company": p["company"],
         "description": (p.get("description") or "")[:DESC_CHARS]}
        for p in batch
    ]
    human = (f"TARGET ROLE: {payload['role']}\nLOCAL CURRENCY: {payload['currency']}\n"
             f"POSTINGS:\n{json.dumps(items)}")
    try:
        result = structured_invoke(BatchExtraction, [SystemMessage(EXTRACT_SYSTEM), HumanMessage(human)])
    except Exception as e:      # never crash the run because one batch failed
        return {"extractions": [], "notes": [f"A batch of {len(batch)} postings could not be analysed: {e}"]}
    valid_ids = {p["id"] for p in batch}
    seen, kept = set(), []
    for item in result.items:
        if item.id in valid_ids and item.id not in seen:   # drop hallucinated / duplicate ids
            seen.add(item.id)
            kept.append(item.model_dump())
    notes = [] if len(kept) == len(batch) else [f"A batch returned {len(kept)} of {len(batch)} postings."]
    return {"extractions": kept, "notes": notes}


def compute_stats_node(state: ScoutState) -> dict:
    stats = compute_stats(state.get("postings", []), state.get("extractions", []),
                          state["plan"]["country_code"])
    notes = []
    if stats["n_unanalysed"]:
        notes.append(f"{stats['n_unanalysed']} postings were not analysed (batch failure or cap) and are excluded.")
    return {"stats": stats, "notes": notes}