"""Day 1 placeholder. Replaced with the real brief writer on Day 2."""
from .state import ScoutState


def write_brief(state: ScoutState) -> dict:
    return {"brief": {"status": "placeholder", "postings_fetched": len(state.get("postings", []))}}