"""Command-line runner. Runs the graph, pauses on interrupt(), resumes with Command(resume=...).

Usage:
    python cli.py "Data Analyst, Bangalore"
    python cli.py "Engineer, Texas" --out samples/ambiguous-engineer-texas
"""
import argparse
import json
import uuid
from pathlib import Path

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
    graph = build_graph()                                           # MemorySaver inside
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}     # one thread = one run
    result = graph.invoke({"raw_request": request, "qa_log": [], "notes": []}, config)

    while (payload := pending_interrupt(graph, config, result)) is not None:
        if "questions" in payload:
            print("\nI need a bit more detail:")
            answer = [input(f"  {i}. {q}\n     > ") for i, q in enumerate(payload["questions"], 1)]
        else:
            print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            answer = input("Press Enter to approve, or type what to change: ")
        result = graph.invoke(Command(resume=answer), config)       # resume the SAME thread
    return result


def save(result: dict, out_dir: str, request: str) -> None:
    """Write the three files the assessment asks for in each sample run."""
    folder = Path(out_dir)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "brief.json").write_text(json.dumps(result["brief"], indent=2), encoding="utf-8")
    (folder / "brief.md").write_text(result["brief_markdown"], encoding="utf-8")
    questions = {"request": request, "clarifying_questions_and_answers": result.get("qa_log", [])}
    (folder / "questions.json").write_text(json.dumps(questions, indent=2), encoding="utf-8")
    print(f"\nSaved brief.json, brief.md and questions.json to {folder}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="*", help="e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--out", help="folder to save brief.json / brief.md / questions.json")
    args = parser.parse_args()
    text = " ".join(args.request) or input("Hiring request (e.g. 'Data Analyst, Bangalore'): ")
    final = run(text)
    print("\n" + final["brief_markdown"])
    if args.out:
        save(final, args.out, text)