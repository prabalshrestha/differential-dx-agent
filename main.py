"""
Patient Triage & Medical Literature Diagnostic Panel
Main entry point — interactive CLI.

Usage:
    python main.py
    python main.py --narrative "Patient is a 32-year-old woman..."
"""
import argparse
import sys
import uuid
from dotenv import load_dotenv

load_dotenv()

from langgraph.types import Command
from src.graph.workflow import get_graph

SAMPLE_NARRATIVE = """
Patient is a 32-year-old woman presenting with a 6-month history of joint pain and
morning stiffness lasting more than 1 hour, primarily in her hands, wrists, and knees.
She reports persistent fatigue and has noticed a butterfly-shaped rash across her cheeks
and nose that worsens with sun exposure. She also mentions occasional chest pain and
episodes of hair loss over the past 3 months. Lab results show a positive ANA (1:320),
low complement levels (C3, C4), and mild thrombocytopenia. She has no significant prior
diagnoses. She is currently taking ibuprofen for pain management. Family history is
notable for her mother having an autoimmune condition (unspecified).
"""


def run_interactive(graph, narrative: str, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}

    print("\n" + "=" * 70)
    print("PATIENT TRIAGE & MEDICAL LITERATURE DIAGNOSTIC PANEL")
    print("=" * 70)
    print(f"\nProcessing patient narrative (thread: {thread_id})...\n")

    # --- Step 1: Run until interrupt ---
    result = graph.invoke({"patient_narrative": narrative}, config=config)

    # Loop to handle HITL interrupts
    while True:
        # Check if we hit an interrupt checkpoint
        state = graph.get_state(config)

        if not state.next:
            # Graph is done
            break

        # We're at an interrupt — extract the interrupt value
        interrupts = state.tasks
        if not interrupts:
            break

        interrupt_value = None
        for task in interrupts:
            if hasattr(task, "interrupts") and task.interrupts:
                interrupt_value = task.interrupts[0].value
                break

        if interrupt_value is None:
            break

        print("\n" + "─" * 70)
        print("CLINICAL NOTE FOR PHYSICIAN REVIEW")
        print("─" * 70)
        print(f"\nDiagnosis: {interrupt_value.get('final_diagnosis', 'See note below')}\n")
        print(interrupt_value.get("clinical_note", ""))
        print("\n" + "─" * 70)

        while True:
            choice = input("\nApprove this clinical note? [y/n]: ").strip().lower()
            if choice in ("y", "yes"):
                resume_value = {"approved": True, "feedback": ""}
                break
            elif choice in ("n", "no"):
                feedback = input("Enter your feedback for revision: ").strip()
                resume_value = {"approved": False, "feedback": feedback}
                break
            else:
                print("Please enter 'y' or 'n'.")

        graph.invoke(Command(resume=resume_value), config=config)

    # --- Final state ---
    final_state = graph.get_state(config).values
    report = final_state.get("final_report", "")

    if report:
        print("\n" + report)
    else:
        print("\n[No final report generated]")

    return final_state


def main():
    parser = argparse.ArgumentParser(description="Medical Diagnostic Panel")
    parser.add_argument("--narrative", type=str, default=None, help="Patient narrative text")
    parser.add_argument("--thread-id", type=str, default=None, help="Session thread ID")
    args = parser.parse_args()

    narrative = args.narrative or SAMPLE_NARRATIVE.strip()
    thread_id = args.thread_id or f"patient-{uuid.uuid4().hex[:8]}"

    if not args.narrative:
        print(f"\nUsing sample narrative (use --narrative to provide your own).")

    graph = get_graph()
    run_interactive(graph, narrative, thread_id)


if __name__ == "__main__":
    main()
