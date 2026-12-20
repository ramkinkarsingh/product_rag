"""Ask a question through the graph and optionally act as the human reviewer.

Usage:
  python main.py "What does the Growth plan cost?"
  python main.py --auto-approve "Can we give 70% off?"
"""

import argparse
import uuid

from pipeline import build_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--auto-approve", action="store_true")
    parser.add_argument("--stream", action="store_true", help="Print node updates as they complete")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph = build_graph()
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial = {
        "question": args.question,
        "attempts": 0,
        "candidates": [],
        "search_log": [],
        "steps": [],
    }

    if args.stream:
        for update in graph.stream(initial, config, stream_mode="updates"):
            print(update)
    else:
        graph.invoke(initial, config)

    state = graph.get_state(config)
    if state.next and "human_review" in state.next:
        values = state.values
        print("\n=== NEEDS HUMAN REVIEW ===")
        print("Why:", values.get("guardrail_report"))
        print("\nDraft:\n" + values.get("draft_answer", ""))
        if args.auto_approve:
            review = {"decision": "approve", "note": "batch"}
        else:
            choice = input("\n[a]pprove / [e]dit / [r]eject? ").strip().lower()[:1]
            if choice == "e":
                decision = "edit"
            elif choice == "r":
                decision = "reject"
            else:
                decision = "approve"
            note = input("Note for the log: ")
            review = {"decision": decision, "note": note}
            if decision == "edit":
                review["edited"] = input("Corrected answer: ")
        graph.update_state(config, {"review": review})
        graph.invoke(None, config)
        state = graph.get_state(config)

    values = state.values
    print("\n=== STEPS ===")
    for step in values.get("steps", []):
        print("  ", step)
    print("\n=== SEARCHES ===")
    for search in values.get("search_log", []):
        print("  ", search)
    print("\n=== ANSWER ===\n" + values.get("final_answer", ""))


if __name__ == "__main__":
    main()

