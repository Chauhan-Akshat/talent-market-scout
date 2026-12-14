
"""Step 4: analyse the postings.

Flow: prepare_batches -> (parallel) analyze_batch x N -> compute_stats_node.

- prepare_batches splits postings into batches.
- fan_out uses LangGraph's Send API to run batches in parallel.
- Each batch extracts structured facts using the LLM.
- Results are merged using the append reducer on `extractions`.
- compute_stats_node calculates all market statistics in Python.
"""
import json
import time

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import Send

from .brief_schemas import BatchExtraction
from .llm import structured_invoke
from .state import ScoutState
from .stats import CURRENCY_BY_COUNTRY, compute_stats


BATCH_SIZE = 25
MAX_ANALYSED = 300
DESC_CHARS = 600
MAX_ATTEMPTS = 3


EXTRACT_SYSTEM = """You extract structured facts from job postings for market analysis.

For EACH posting return exactly one item:

- id: Copy the posting ID exactly.

- is_relevant: True if the posting is for the TARGET ROLE or a close
  variant. Include junior, associate, mid-level and senior versions
  when the user has NOT specified seniority.
  If seniority is specified, exclude clearly mismatched levels.
  Exclude unrelated professions and different job families.

- skills: Extract concrete technical skills, tools, technologies,
  programming languages, platforms and recognised methodologies.
  Use standard full names (PostgreSQL, not Postgres).
  Exclude generic concepts such as Data Science, Analytics,
  Data Analysis, Reporting and Business Intelligence unless they
  refer to a specific tool or methodology.
  Exclude soft skills, industry domains, payment methods, products
  sold by the employer and company names.
  No duplicates. Empty list if none are explicitly mentioned.

- salary_in_text: Only extract salary explicitly stated in the
  description. Return low, high, period (hour/month/year) and
  ISO currency code. Otherwise null. Never guess.

Return exactly one item per input posting."""


def prepare_batches(state: ScoutState) -> dict:
    """Sort postings by recency and split them into manageable batches."""
    postings = sorted(
        state.get("postings", []),
        key=lambda p: p.get("created") or "",
        reverse=True,
    )

    notes = []

    if len(postings) > MAX_ANALYSED:
        notes.append(
            f"Large result set: analysing the {MAX_ANALYSED} most recent "
            f"of {len(postings)} postings."
        )
        postings = postings[:MAX_ANALYSED]

    batches = [
        postings[i:i + BATCH_SIZE]
        for i in range(0, len(postings), BATCH_SIZE)
    ]

    notes.append(
        f"Analysing {len(postings)} postings in {len(batches)} "
        f"batch(es) of up to {BATCH_SIZE}."
    )

    return {"batches": batches, "notes": notes}


def fan_out(state: ScoutState) -> list[Send]:
    """Dispatch each batch as a parallel LangGraph task."""
    role = state["request"]["role"]
    currency = CURRENCY_BY_COUNTRY.get(
        state["plan"]["country_code"], "UNKNOWN"
    )
    batches = state.get("batches") or [[]]

    return [
        Send(
            "analyze_batch",
            {
                "batch": batch,
                "role": role,
                "currency": currency,
            },
        )
        for batch in batches
    ]


def analyze_batch(payload: dict) -> dict:
    """Extract structured facts from one batch, retrying temporary failures."""
    batch = payload["batch"]

    if not batch:
        return {"extractions": []}

    items = [
        {
            "id": p["id"],
            "title": p["title"],
            "company": p["company"],
            "description": (p.get("description") or "")[:DESC_CHARS],
        }
        for p in batch
    ]

    human = (
        f"TARGET ROLE: {payload['role']}\n"
        f"LOCAL CURRENCY: {payload['currency']}\n"
        f"POSTINGS:\n{json.dumps(items)}"
    )

    result = None
    last_error = None

    for attempt in range(MAX_ATTEMPTS):
        try:
            result = structured_invoke(
                BatchExtraction,
                [
                    SystemMessage(EXTRACT_SYSTEM),
                    HumanMessage(human),
                ],
            )
            break

        except Exception as e:
            last_error = e

            if attempt < MAX_ATTEMPTS - 1:
                delay = 2 * (attempt + 1)
                time.sleep(delay)

    if result is None:
        return {
            "extractions": [],
            "notes": [
                f"A batch of {len(batch)} postings failed after "
                f"{MAX_ATTEMPTS} attempts: {last_error}"
            ],
        }

    # Only accept IDs belonging to this batch.
    # Ignore duplicate or unexpected IDs returned by the model.
    valid_ids = {p["id"] for p in batch}
    seen = set()
    kept = []

    for item in result.items:
        if item.id in valid_ids and item.id not in seen:
            seen.add(item.id)
            kept.append(item.model_dump())

    notes = []

    if len(kept) != len(batch):
        notes.append(
            f"A batch returned {len(kept)} of {len(batch)} postings."
        )

    return {
        "extractions": kept,
        "notes": notes,
    }


def compute_stats_node(state: ScoutState) -> dict:
    """Calculate final statistics from the available structured extractions."""
    stats = compute_stats(
        state.get("postings", []),
        state.get("extractions", []),
        state["plan"]["country_code"],
    )

    notes = []

    if stats["n_unanalysed"]:
        notes.append(
            f"{stats['n_unanalysed']} postings were not analysed "
            "(batch failure or cap) and are excluded."
        )

    return {
        "stats": stats,
        "notes": notes,
    }
