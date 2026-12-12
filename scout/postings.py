"""Pure helper functions for postings (no LLM, no LangGraph) so they are easy to unit-test."""


def norm(text: str | None) -> str:
    """Lowercase and collapse whitespace."""
    return " ".join((text or "").lower().split())


def dedupe(postings: list[dict]) -> list[dict]:
    """Remove duplicates: same Adzuna id, or same (title, company, location)."""
    seen_ids: set[str] = set()
    seen_keys: set[tuple] = set()
    unique = []
    for p in postings:
        key = (norm(p.get("title")), norm(p.get("company")), norm(p.get("location")))
        if p.get("id") in seen_ids or key in seen_keys:
            continue
        seen_ids.add(p.get("id"))
        seen_keys.add(key)
        unique.append(p)
    return unique


def count_relevant(postings: list[dict], title_variants: list[str]) -> int:
    """Cheap relevance check used for routing: the posting title must share at least
    half of the words of one of the searched title variants."""
    variant_words = [set(norm(v).split()) for v in title_variants]
    count = 0
    for p in postings:
        words = set(norm(p.get("title")).split())
        if any(v and len(v & words) >= max(1, len(v) / 2) for v in variant_words):
            count += 1
    return count