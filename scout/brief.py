"""Step 5: write the structured brief (JSON + Markdown).

The LLM only writes wording (summary, finding sentences, title, outlook). Numbers, counts,
confidence tags and the salary band are filled in by code from stats.py, so they always
trace back to real postings.
"""
import json

from langchain_core.messages import HumanMessage, SystemMessage

from .brief_schemas import (BriefDraft, HiringOutlook, Insight, MarketBrief,
                            Recommendations, RunNotes)
from .llm import structured_invoke
from .state import ScoutState
from .stats import HIGH_N, MEDIUM_N, build_facts, salary_band_text

BRIEF_SYSTEM = """You write a talent-market brief that a customer success manager hands to a client.
You receive FACTS computed from real job postings. Rules:
1. Use ONLY numbers that appear in FACTS. Never invent, estimate or recompute numbers.
2. insights: write 4-6 items. Each uses exactly one fact_id from FACTS and states the finding
   in one clear sentence including its numbers. Use different fact_ids.
3. summary: 2-3 sentences that include at least two concrete numbers from FACTS.
4. suggested_title: the standard, most useful job title for the ad.
5. top_skills: 5-8 skills copied from the top_skills fact, most requested first.
6. outlook: exactly one of Favourable / Competitive / Hard to fill, plus a one-line reason.
   You only see demand-side data (postings), so reason from these signals:
   - Favourable: modest posting volume, many different employers, pay disclosed looks standard.
   - Competitive: high volume and many employers chasing the same profile; pay and ad quality matter.
   - Hard to fill: niche or demanding skill mix, concentrated demand, or wide/high pay hinting at
     scarce talent.
   Mention that the rating is inferred from demand signals.
   The one-line reason must cite at least one number from FACTS.
Keep wording plain and client-ready."""


def empty_brief(state: ScoutState, reason: str) -> MarketBrief:
    """Graceful output when there is nothing (or nothing usable) to analyse."""
    req, stats = state["request"], state["stats"]
    return MarketBrief(
        role=req["role"], location=req["location"],
        summary=reason, insights=[],
        recommendations=Recommendations(suggested_title=req["role"],
                                        salary_band=salary_band_text(stats), top_skills=[]),
        hiring_outlook=HiringOutlook(
            rating="Competitive",
            reason="Insufficient data: this is a neutral placeholder, not a real assessment."),
        run_notes=_run_notes(state),
    )


def _run_notes(state: ScoutState) -> RunNotes:
    stats = state["stats"]
    notes = list(dict.fromkeys(state.get("notes", [])))    # de-duplicate, keep order
    return RunNotes(
        questions_and_answers=state.get("qa_log", []),
        postings_fetched=stats["n_fetched"], postings_analysed=stats["n_analysed"],
        relevant_postings=stats["n_relevant"], search_retries=state.get("retries", 0),
        assumptions_and_notes=notes,
    )


def write_brief(state: ScoutState) -> dict:
    stats = state["stats"]
    req = state["request"]
    if stats["n_relevant"] == 0:
        brief = empty_brief(state, f"No relevant postings were found for {req['role']} in "
                                   f"{req['location']}, so no market brief could be produced.")
        return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief)}

    facts = build_facts(stats)
    by_id = {f["id"]: f for f in facts}
    try:
        draft: BriefDraft = structured_invoke(BriefDraft, [
            SystemMessage(BRIEF_SYSTEM),
            HumanMessage(json.dumps({"role": req["role"], "location": req["location"], "FACTS": facts})),
        ])
    except Exception as e:
        brief = empty_brief(state, f"The brief writer failed ({e}). Raw statistics are in the run notes.")
        return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief)}

    extra_notes = []
    # Attach evidence count + confidence from CODE; drop insights citing unknown facts.
    insights = []
    for d in draft.insights:
        fact = by_id.get(d.fact_id)
        if fact:
            insights.append(Insight(finding=d.finding, fact_id=d.fact_id,
                                    confidence=fact["confidence"], n_postings=fact["n"]))
        else:
            extra_notes.append(f"Dropped an insight that cited unknown fact '{d.fact_id}'.")
    # Keep only skills that really appear in the stats.
    real = {s["skill"].lower(): s["skill"] for s in stats["skills"]}
    skills = [real[s.lower()] for s in draft.top_skills if s.lower() in real][:8]
    if not skills:
        skills = [s["skill"] for s in stats["skills"][:5]]

    state = {**state, "notes": state.get("notes", []) + extra_notes}
    brief = MarketBrief(
        role=req["role"], location=req["location"], summary=draft.summary, insights=insights,
        recommendations=Recommendations(suggested_title=draft.suggested_title,
                                        salary_band=salary_band_text(stats), top_skills=skills),
        hiring_outlook=HiringOutlook(rating=draft.outlook, reason=draft.outlook_reason),
        run_notes=_run_notes(state),
    )
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief)}


def render_markdown(b: MarketBrief) -> str:
    n = b.run_notes
    lines = [f"# Talent Market Brief: {b.role}, {b.location}", "",
             "## Summary", b.summary, "", "## Insights",
             "| Finding | Confidence | Postings behind it |", "|---|---|---|"]
    for i in b.insights:
        lines.append(f"| {i.finding} | {i.confidence} | {i.n_postings} |")
    lines += ["", "## Recommendations",
              f"- **Suggested job title:** {b.recommendations.suggested_title}",
              f"- **Salary band:** {b.recommendations.salary_band}",
              f"- **Lead the job description with:** {', '.join(b.recommendations.top_skills) or 'n/a'}",
              "", f"## Hiring outlook: {b.hiring_outlook.rating}", b.hiring_outlook.reason, "",
              "## Run notes",
              f"- Postings fetched: {n.postings_fetched}; analysed: {n.postings_analysed}; "
              f"relevant: {n.relevant_postings}; search retries: {n.search_retries}"]
    if n.questions_and_answers:
        lines.append("- Clarifying questions asked:")
        lines += [f"  - Q: {qa['question']} A: {qa['answer']}" for qa in n.questions_and_answers]
    else:
        lines.append("- Clarifying questions asked: none (request was clear)")
    lines += [f"- {x}" for x in n.assumptions_and_notes]
    lines += ["", f"_Confidence: High = {HIGH_N}+ supporting postings, Medium = {MEDIUM_N}-{HIGH_N - 1}, "
                  f"Low = fewer than {MEDIUM_N}. Pay findings drop one level if pay is widely spread._"]
    return "\n".join(lines)