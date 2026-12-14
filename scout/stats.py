"""All numbers in the brief are computed HERE, in plain Python, never by the LLM.

The LLM only reads each posting and extracts structured facts (relevant? which skills?
pay mentioned in text?). This file does the counting, so every figure is traceable.
This module has no LLM and no LangGraph imports, which makes it easy to unit-test.
"""
from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Optional

# ----------------------------------------------------------------------- constants
CURRENCY_BY_COUNTRY = {
    "in": "INR", "us": "USD", "gb": "GBP", "au": "AUD", "ca": "CAD", "sg": "SGD",
    "nz": "NZD", "de": "EUR", "fr": "EUR", "nl": "EUR", "it": "EUR", "es": "EUR",
    "at": "EUR", "be": "EUR", "pl": "PLN", "br": "BRL", "mx": "MXN", "za": "ZAR", "ch": "CHF",
}
# Convert any pay period to a per-year figure (2080 = 40 hours x 52 weeks)
PERIOD_TO_ANNUAL = {"year": 1, "month": 12, "hour": 2080}

# Confidence thresholds (justify these in your write-up):
#   n >= 30  -> High    (30 is the classic minimum for a stable median/share)
#   n >= 10  -> Medium  (partial evidence, share with a caveat)
#   n <  10  -> Low     (directional only)
# Pay findings are also downgraded one level if the middle 50% spans more than 60% of the
# median, because widely spread pay means mixed evidence.
HIGH_N = 30
MEDIUM_N = 10
WIDE_SPREAD = 0.6

# Merge spelling variants. Key = lowercase variant, value = canonical display name.
SKILL_ALIASES = {
    "postgres": "PostgreSQL", "postgresql": "PostgreSQL", "postgre sql": "PostgreSQL",
    "mysql": "MySQL", "mongo": "MongoDB", "mongodb": "MongoDB",
    "js": "JavaScript", "javascript": "JavaScript", "ecmascript": "JavaScript",
    "ts": "TypeScript", "typescript": "TypeScript",
    "node": "Node.js", "nodejs": "Node.js", "node.js": "Node.js",
    "react": "React", "reactjs": "React", "react.js": "React",
    "excel": "Excel", "ms excel": "Excel", "microsoft excel": "Excel",
    "power bi": "Power BI", "powerbi": "Power BI", "microsoft power bi": "Power BI",
    "aws": "AWS", "amazon web services": "AWS",
    "gcp": "GCP", "google cloud": "GCP", "google cloud platform": "GCP",
    "azure": "Azure", "microsoft azure": "Azure",
    "k8s": "Kubernetes", "kubernetes": "Kubernetes",
    "ml": "Machine Learning", "machine learning": "Machine Learning",
    "golang": "Go", "sql": "SQL", "python": "Python", "tableau": "Tableau",
}


# ----------------------------------------------------------------------- small helpers
def canonical_skill(raw: str) -> Optional[str]:
    """Normalise one skill string, or return None if it is empty/garbage."""
    if not raw:
        return None
    s = " ".join(raw.strip().split())
    if not s or len(s) > 40:
        return None
    return SKILL_ALIASES.get(s.lower(), s[0].upper() + s[1:])


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile (q between 0 and 1) of an already sorted list."""
    if not sorted_values:
        raise ValueError("empty list")
    pos = (len(sorted_values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def parse_date(text: Optional[str]) -> Optional[datetime]:
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def confidence(n: int, spread: Optional[float] = None) -> str:
    """Confidence tag from the number of supporting postings (and optional pay spread)."""
    level = 2 if n >= HIGH_N else 1 if n >= MEDIUM_N else 0
    if spread is not None and spread > WIDE_SPREAD and level > 0:
        level -= 1
    return ["Low", "Medium", "High"][level]


def annual_pay(posting: dict, extraction: Optional[dict], local_currency: str):
    """Return (low, high) as ANNUAL pay in the local currency, or None if not disclosed.

    1. Real Adzuna salary (not predicted) is already annual local currency.
    2. Otherwise use pay quoted in the posting text, converting hourly/monthly to annual.
    3. Predicted salaries and other currencies are ignored (counted as 'not disclosed').
    """
    lo, hi = posting.get("salary_min"), posting.get("salary_max")
    if lo and not posting.get("salary_is_predicted"):
        return (min(lo, hi or lo), max(lo, hi or lo))
    mention = (extraction or {}).get("salary_in_text")
    if mention and (mention.get("low") or mention.get("high")):
        currency = (mention.get("currency") or local_currency).upper()
        if currency != local_currency:
            return None
        factor = PERIOD_TO_ANNUAL.get(mention.get("period") or "year", 1)
        a = mention.get("low") or mention.get("high")
        b = mention.get("high") or mention.get("low")
        return (min(a, b) * factor, max(a, b) * factor)
    return None


# ----------------------------------------------------------------------- main computation
def compute_stats(postings: list[dict], extractions: list[dict], country_code: str,
                  now: Optional[datetime] = None) -> dict:
    now = now or datetime.now(timezone.utc)
    currency = CURRENCY_BY_COUNTRY.get(country_code, "UNKNOWN")
    ex_by_id = {e["id"]: e for e in extractions}
    analysed = [p for p in postings if p["id"] in ex_by_id]
    relevant = [p for p in analysed if ex_by_id[p["id"]].get("is_relevant")]
    n_rel = len(relevant)

    # --- demand: top employers
    employers = Counter(p["company"].strip() for p in relevant if p.get("company", "").strip())
    top_employers = [{"name": n, "postings": c} for n, c in employers.most_common(5)]

    # --- demand: recency (age in days of relevant postings)
    ages = []
    for p in relevant:
        dt = parse_date(p.get("created"))
        if dt:
            ages.append(max(0.0, (now - dt).total_seconds() / 86400))
    recency = None
    if ages:
        recency = {
            "n": len(ages),
            "median_age_days": round(median(ages), 1),
            "share_last_7_days": round(sum(a <= 7 for a in ages) / len(ages), 3),
        }

    # --- compensation (annual, one currency)
    pays = []
    for p in relevant:
        pay = annual_pay(p, ex_by_id[p["id"]], currency)
        if pay:
            pays.append((pay[0] + pay[1]) / 2)   # midpoint of the posting's range
    pay_stats = None
    if pays:
        pays.sort()
        med = median(pays)
        p25, p75 = percentile(pays, 0.25), percentile(pays, 0.75)
        pay_stats = {
            "n_disclosed": len(pays), "currency": currency, "period": "year",
            "median": round(med), "p25": round(p25), "p75": round(p75),
            "spread": round((p75 - p25) / med, 3) if med else None,
        }

    # --- skills: counted ONCE per posting, variants merged
    counts: Counter = Counter()
    display: dict[str, str] = {}
    for p in relevant:
        seen = set()
        for raw in ex_by_id[p["id"]].get("skills", []):
            name = canonical_skill(raw)
            if name:
                key = name.lower()
                display.setdefault(key, name)
                seen.add(key)
        counts.update(seen)
    skills = [
        {"skill": display[k], "postings": c, "share": round(c / n_rel, 3)}
        for k, c in counts.most_common(15)
    ]

    return {
        "n_fetched": len(postings), "n_analysed": len(analysed),
        "n_unanalysed": len(postings) - len(analysed), "n_relevant": n_rel,
        "currency": currency, "top_employers": top_employers,
        "distinct_employers": len(employers), "recency": recency,
        "pay": pay_stats, "pay_disclosure_share": round(len(pays) / n_rel, 3) if n_rel else 0.0,
        "skills": skills,
    }


# ----------------------------------------------------------------------- facts for the LLM
def build_facts(stats: dict) -> list[dict]:
    """Turn stats into numbered FACTS. Each fact has the evidence count and confidence tag
    that will appear on the matching insight."""
    n = stats["n_relevant"]
    facts = [
        {"id": "demand_volume", "n": n, "confidence": confidence(n),
         "values": {"relevant_postings": n, "fetched": stats["n_fetched"],
                    "analysed": stats["n_analysed"]}},
        {"id": "top_employers", "n": n, "confidence": confidence(n),
         "values": {"top_employers": stats["top_employers"],
                    "distinct_employers": stats["distinct_employers"]}},
        {"id": "pay_disclosure", "n": n, "confidence": confidence(n),
         "values": {"share_of_postings_disclosing_pay": stats["pay_disclosure_share"]}},
        {"id": "top_skills", "n": n, "confidence": confidence(n),
         "values": {"skills": stats["skills"]}},
    ]
    if stats["recency"]:
        r = stats["recency"]
        facts.append({"id": "demand_recency", "n": r["n"], "confidence": confidence(r["n"]),
                      "values": {"median_age_days": r["median_age_days"],
                                 "share_posted_last_7_days": r["share_last_7_days"]}})
    if stats["pay"]:
        p = stats["pay"]
        facts.append({"id": "compensation", "n": p["n_disclosed"],
                      "confidence": confidence(p["n_disclosed"], p["spread"]),
                      "values": {"median": p["median"], "middle_50_percent": [p["p25"], p["p75"]],
                                 "currency": p["currency"], "period": "year",
                                 "postings_with_pay": p["n_disclosed"]}})
    return facts


def format_salary(value: float, currency: str) -> str:
    """Format annual salary in a readable currency-specific format."""
    if currency == "INR":
        if value >= 10_000_000:
            amount = value / 10_000_000
            unit = "crore"
        else:
            amount = value / 100_000
            unit = "lakh"

        formatted = f"{amount:.1f}".rstrip("0").rstrip(".")
        return f"₹{formatted} {unit}"

    return f"{currency} {value:,.0f}"


def salary_band_text(stats: dict) -> str:
    p = stats.get("pay")
    if not p:
        return "Not enough disclosed salary data to recommend a band."

    low = format_salary(p["p25"], p["currency"])
    high = format_salary(p["p75"], p["currency"])
    med = format_salary(p["median"], p["currency"])

    text = (
        f"{low} - {high} per annum "
        f"(median {med}; based on {p['n_disclosed']} postings that disclose pay)"
    )

    if p["n_disclosed"] < MEDIUM_N:
        text += ". Low confidence: very few postings disclose pay; treat as directional only."

    return text