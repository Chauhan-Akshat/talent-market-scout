
"""Streamlit UI for Talent Market Scout."""

import json
import uuid
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv(override=True)

from scout.graph import build_graph


st.set_page_config(
    page_title="Talent Market Scout",
    page_icon="📊",
    layout="wide",
)

st.title("Talent Market Scout")
st.caption(
    "Enter a hiring request. The agent may ask questions, "
    "then builds an evidence-backed market brief."
)

ss = st.session_state

if "graph" not in ss:
    ss.graph = build_graph()
    ss.config = None
    ss.result = None
    ss.pause_count = 0


def pending_payload():
    """Return the pending interrupt for the current thread."""
    if ss.config is None:
        return None

    for task in ss.graph.get_state(ss.config).tasks:
        if task.interrupts:
            return task.interrupts[0].value

    return None


def resume(answer):
    ss.pause_count += 1

    with st.spinner("Agent is working..."):
        ss.result = ss.graph.invoke(
            Command(resume=answer),
            ss.config,
        )

    st.rerun()


def format_salary(job):
    """Format salary without presenting predicted pay as disclosed."""
    if job.get("salary_is_predicted"):
        return "Not disclosed (Adzuna estimate)"

    low = job.get("salary_min")
    high = job.get("salary_max")

    if low and high:
        return f"{low:,.0f} – {high:,.0f}"
    if low:
        return f"From {low:,.0f}"
    if high:
        return f"Up to {high:,.0f}"

    return "Not disclosed"


def format_date(value):
    """Convert Adzuna's ISO date into a readable date."""
    if not value:
        return "Date unavailable"

    try:
        date = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return date.strftime("%d %b %Y")
    except (ValueError, TypeError):
        return str(value)


def display_job(job):
    """Display one job posting."""
    title = job.get("title") or "Untitled position"
    company = job.get("company") or "Company unavailable"

    with st.expander(f"{title} — {company}"):
        col1, col2 = st.columns(2)

        col1.write(f"**Company:** {company}")
        col1.write(f"**Location:** {job.get('location') or 'Not specified'}")
        col1.write(f"**Salary:** {format_salary(job)}")

        col2.write(f"**Posted:** {format_date(job.get('created'))}")
        col2.write(
            f"**Employment type:** {job.get('contract_time') or 'Not specified'}"
        )

        description = job.get("description")
        if description:
            st.write("**Description**")
            st.write(description)

        url = job.get("url")
        if url:
            st.link_button("Apply for this job", url)

        st.caption(f"Adzuna posting ID: {job.get('id', 'Unavailable')}")


def display_job_group(title, description, postings):
    """Display a classified group of postings."""
    st.subheader(f"{title} ({len(postings)})")

    if description:
        st.caption(description)

    if not postings:
        st.info("No postings in this category.")
        return

    for job in postings:
        display_job(job)


def display_jobs(postings, extractions):
    """Separate relevant, adjacent and unanalysed job postings."""

    st.markdown("---")
    st.header("Job Listings")

    if not postings:
        st.info("No job postings were returned.")
        return

    extraction_by_id = {
        item["id"]: item
        for item in extractions
    }

    relevant = []
    adjacent = []
    unanalysed = []

    for job in postings:
        extraction = extraction_by_id.get(job.get("id"))

        if extraction is None:
            unanalysed.append(job)
        elif extraction.get("is_relevant"):
            relevant.append(job)
        else:
            adjacent.append(job)

    # Overview metrics
    c1, c2, c3 = st.columns(3)

    c1.metric("Relevant matches", len(relevant))
    c2.metric("Other postings", len(adjacent))
    c3.metric("Not analysed", len(unanalysed))

    st.caption(
        f"{len(postings)} total postings fetched and "
        f"{len(relevant)} classified as relevant to your search."
    )

    # Relevant matches appear first.
    display_job_group(
        "Relevant Matches",
        "Postings classified by the agent as matching your requested role.",
        relevant,
    )

    # Keep adjacent results available without cluttering the main view.
    with st.expander(
        f"Other Discovered Postings ({len(adjacent)})",
        expanded=False,
    ):
        st.caption(
            "These postings were analysed but were not classified "
            "as relevant to the requested role."
        )

        for job in adjacent:
            display_job(job)

    # Show unanalysed jobs separately.
    if unanalysed:
        with st.expander(
            f"Unanalysed Postings ({len(unanalysed)})",
            expanded=False,
        ):
            st.warning(
                "These postings could not be classified. "
                "They are not counted as relevant matches."
            )

            for job in unanalysed:
                display_job(job)


# -------------------------------------------------------
# Hiring request
# -------------------------------------------------------

with st.form("new_request"):
    text = st.text_input(
        "Hiring request",
        placeholder="e.g. Data Analyst, Bangalore",
    )
    run_clicked = st.form_submit_button("Run agent")


if run_clicked and text.strip():
    ss.config = {
        "configurable": {
            "thread_id": str(uuid.uuid4())
        }
    }

    ss.pause_count = 0
    ss.result = None

    with st.spinner("Agent is working..."):
        ss.result = ss.graph.invoke(
            {
                "raw_request": text.strip(),
                "qa_log": [],
                "notes": [],
            },
            ss.config,
        )

    st.rerun()


# -------------------------------------------------------
# Human-in-the-loop interactions
# -------------------------------------------------------

payload = pending_payload()

if payload and "questions" in payload:
    st.subheader("The agent needs a bit more detail")

    with st.form("answers"):
        answers = [
            st.text_input(q, key=f"ans_{ss.pause_count}_{i}")
            for i, q in enumerate(payload["questions"])
        ]

        submitted = st.form_submit_button("Continue")

    if submitted:
        resume(answers)


elif payload and "plan" in payload:
    st.subheader("Review the search plan")
    st.json(payload["plan"])

    with st.form("plan_review"):
        change = st.text_input(
            "Requested changes (leave empty to approve)",
            key=f"plan_{ss.pause_count}",
        )

        submitted = st.form_submit_button("Continue")

    if submitted:
        resume(change)


# -------------------------------------------------------
# Final market brief and job listings
# -------------------------------------------------------

elif ss.result:

    if ss.result.get("brief_markdown"):
        st.markdown("---")
        st.markdown(ss.result["brief_markdown"])

        c1, c2 = st.columns(2)

        c1.download_button(
            "Download brief.json",
            json.dumps(
                ss.result.get("brief", {}),
                indent=2,
            ),
            "brief.json",
            mime="application/json",
        )

        c2.download_button(
            "Download brief.md",
            ss.result["brief_markdown"],
            "brief.md",
            mime="text/markdown",
        )

    # Read the completed graph state.
    final_state = ss.graph.get_state(ss.config).values

    display_jobs(
        final_state.get("postings", []),
        final_state.get("extractions", []),
    )
