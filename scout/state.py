"""The typed graph state. Every field is documented so you can explain it field by field.

total=False means a node only has to return the keys it changes.
Fields wrapped in Annotated[..., operator.add] use a *reducer*: when a node returns
a list for that key, LangGraph APPENDS it instead of overwriting. This matters when
several parallel nodes write to the same key (see extractions).
"""
import operator
from typing import Annotated, TypedDict


class ScoutState(TypedDict, total=False):
    # ---- Step 1: intake ----
    raw_request: str                 # exactly what the user typed, e.g. "Engineer, Texas"
    request: dict                    # HiringRequest (role, location, country_code, ...) as a dict

    # ---- Step 2: human-in-the-loop ----
    is_clear: bool                   # read by the clarify-or-skip conditional edge
    pending_questions: list[str]     # the 1-3 questions currently shown to the user
    clarify_rounds: int              # how many times we have asked (capped at 2)
    qa_log: Annotated[list[dict], operator.add]   # every {question, answer} pair, appended

    # ---- Step 3: plan and gather ----
    plan: dict                       # SearchPlan: title variants, location, days, targets
    plan_approved: bool              # set by the optional approve_plan pause (Day 3)
    postings: list[dict]             # deduplicated postings (overwritten on every fetch)
    relevant_count: int              # read by the enough-postings-or-broaden edge
    retries: int                     # how many times we broadened (max 2)

    # ---- Step 4: analysis ----
    batches: list[list[dict]]        # postings split into batches for parallel analysis
    extractions: Annotated[list[dict], operator.add]  # per-posting LLM output, from all batches
    stats: dict                      # numbers computed in Python (counts, median, quartiles...)

    # ---- Step 5: output ----
    brief: dict                      # the final MarketBrief as JSON-able dict
    brief_markdown: str              # the same brief as readable Markdown

    # ---- Transparency ----
    notes: Annotated[list[str], operator.add]     # assumptions, warnings, failures -> run notes