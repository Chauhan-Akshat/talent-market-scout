from datetime import datetime, timezone

from scout.stats import (annual_pay, build_facts, canonical_skill, compute_stats, confidence,
                         percentile, salary_band_text)

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def posting(id, company="Acme", created="2026-12-10T00:00:00Z", lo=None, hi=None, predicted=False):
    return {"id": id, "title": "Data Analyst", "company": company, "created": created,
            "salary_min": lo, "salary_max": hi, "salary_is_predicted": predicted}


def ex(id, skills=(), relevant=True, mention=None):
    return {"id": id, "is_relevant": relevant, "skills": list(skills), "salary_in_text": mention}


def test_skill_variants_are_merged():
    assert canonical_skill("Postgres") == canonical_skill("PostgreSQL") == "PostgreSQL"
    assert canonical_skill("  ") is None


def test_skill_counted_once_per_posting():
    posts = [posting("1"), posting("2")]
    exs = [ex("1", ["SQL", "sql", "SQL"]), ex("2", ["Postgres", "PostgreSQL"])]
    s = compute_stats(posts, exs, "in", NOW)
    counts = {x["skill"]: x["postings"] for x in s["skills"]}
    assert counts == {"SQL": 1, "PostgreSQL": 1}


def test_real_salary_used_predicted_ignored():
    assert annual_pay(posting("1", lo=600000, hi=800000), None, "INR") == (600000, 800000)
    assert annual_pay(posting("1", lo=600000, hi=800000, predicted=True), None, "INR") is None


def test_hourly_text_salary_converted_to_annual():
    mention = {"low": 500, "high": 500, "period": "hour", "currency": "INR"}
    assert annual_pay(posting("1"), ex("1", mention=mention), "INR") == (1_040_000, 1_040_000)


def test_other_currency_not_mixed_in():
    mention = {"low": 50, "high": 60, "period": "hour", "currency": "USD"}
    assert annual_pay(posting("1"), ex("1", mention=mention), "INR") is None


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 0.5) == 3
    assert percentile([10, 20, 30, 40], 0.25) == 17.5


def test_confidence_thresholds():
    assert confidence(30) == "High" and confidence(29) == "Medium"
    assert confidence(10) == "Medium" and confidence(9) == "Low"
    assert confidence(40, spread=0.9) == "Medium"      # wide pay spread downgrades one level


def test_full_stats_and_pay_disclosure():
    posts = [posting(str(i), company="A" if i < 3 else "B", lo=100000 * (i + 1) if i < 4 else None,
                     hi=100000 * (i + 1) if i < 4 else None) for i in range(6)]
    exs = [ex(str(i), ["SQL"], relevant=(i != 5)) for i in range(6)]
    s = compute_stats(posts, exs, "in", NOW)
    assert s["n_relevant"] == 5
    assert s["pay"]["n_disclosed"] == 4 and s["pay"]["median"] == 250000
    assert s["pay_disclosure_share"] == 0.8
    assert s["top_employers"][0] == {"name": "A", "postings": 3}
    assert s["recency"]["median_age_days"] == 2.0
    assert "INR" in salary_band_text(s)
    assert {f["id"] for f in build_facts(s)} >= {"demand_volume", "compensation", "top_skills"}


def test_empty_inputs_do_not_crash():
    s = compute_stats([], [], "in", NOW)
    assert s["n_relevant"] == 0 and s["pay"] is None and s["skills"] == []
    assert "Not enough" in salary_band_text(s)
    build_facts(s)


def test_posting_without_extraction_is_excluded():
    s = compute_stats([posting("1"), posting("2")], [ex("1", ["SQL"])], "in", NOW)
    assert s["n_analysed"] == 1 and s["n_unanalysed"] == 1