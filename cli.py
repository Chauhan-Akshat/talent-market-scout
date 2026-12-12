"""Command-line runner. Runs the graph, pauses on interrupt(), resumes with Command(resume=...)."""
import json
import sys
import uuid

from dotenv import load_dotenv
from langgraph.types import Command

load_dotenv()  # must run before the graph creates any model

from scout.graph import build_graph  # noqa: E402


def pending_interrupt(graph, config, result):
    """Return the payload of the pending interrupt, or None if the run finished."""
    if isinstance(result, dict) and result.get("__interrupt__"):
        return result["__interrupt__"][0].value
    for task in graph.get_state(config).tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None


def run(request: str) -> dict:
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}   # one thread = one run
    result = graph.invoke({"raw_request": request, "qa_log": [], "notes": []}, config)

    while (payload := pending_interrupt(graph, config, result)) is not None:
        if "questions" in payload:
            print("\nI need a bit more detail:")
            answer = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
        else:
            print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            answer = input("Press Enter to approve, or type what to change: ")
        result = graph.invoke(Command(resume=answer), config)   # resume the SAME thread
    return result


if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) or input("Hiring request (e.g. 'Data Analyst, Bangalore'): ")
    out = run(text)
    print(f"\nPostings: {len(out['postings'])}  relevant: {out['relevant_count']}  retries: {out['retries']}")
    print("Notes:\n  - " + "\n  - ".join(out["notes"]))
    print(json.dumps(out["brief"], indent=2))