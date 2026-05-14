"""
LangGraph StateGraph definition.

Flow:
  intake → rag_retrieval → [diagnostician_a ‖ diagnostician_b] → attending
       → human_review (interrupt) → attending (on rejection) | tools → report → END
"""
import json
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from src.state import DiagnosticState
from src.agents.intake_agent import intake_node
from src.agents.diagnostician_a import diagnostician_a_node
from src.agents.diagnostician_b import diagnostician_b_node
from src.agents.attending_agent import attending_node
from src.rag.retriever import rag_retrieval_node
from src.tools.clinical_trials import run_clinical_trials_search
from src.tools.openfda import run_drug_safety_check
from src.config import MAX_HITL_ITERATIONS


# ---------------------------------------------------------------------------
# Tools node
# ---------------------------------------------------------------------------

def tools_node(state: DiagnosticState) -> dict:
    attending_output = state.get("attending_output", {})
    final_diagnosis = attending_output.get("final_diagnosis", "")
    medications = attending_output.get("recommended_medications", [])

    trials = []
    if final_diagnosis:
        trials = run_clinical_trials_search(final_diagnosis)

    drug_safety = []
    if medications:
        drug_safety = run_drug_safety_check(medications)

    return {"clinical_trials": trials, "drug_safety": drug_safety}


# ---------------------------------------------------------------------------
# Human-in-the-loop node
# ---------------------------------------------------------------------------

def human_review_node(state: DiagnosticState) -> dict:
    """Interrupt execution so a human physician can review the clinical note."""
    feedback = interrupt({
        "clinical_note": state.get("clinical_note", ""),
        "final_diagnosis": state.get("attending_output", {}).get("final_diagnosis", ""),
        "prompt": (
            "Review the clinical note above.\n"
            "Respond with: {'approved': true} OR "
            "{'approved': false, 'feedback': 'your feedback here'}"
        ),
    })

    approved = feedback.get("approved", False)
    doctor_feedback = feedback.get("feedback", "") if not approved else ""
    iteration = state.get("iteration_count", 0) + 1

    return {
        "approved": approved,
        "human_feedback": doctor_feedback,
        "iteration_count": iteration,
    }


# ---------------------------------------------------------------------------
# Report assembly node
# ---------------------------------------------------------------------------

def report_node(state: DiagnosticState) -> dict:
    attending_output = state.get("attending_output", {})
    trials = state.get("clinical_trials", [])
    drug_safety = state.get("drug_safety", [])

    lines = [
        "=" * 70,
        "PATIENT TRIAGE & MEDICAL LITERATURE DIAGNOSTIC PANEL",
        "FINAL CLINICAL REPORT",
        "=" * 70,
        "",
        f"FINAL DIAGNOSIS: {attending_output.get('final_diagnosis', 'N/A')}",
        "",
        "── CLINICAL NOTE (SOAP) ──",
        attending_output.get("clinical_note", ""),
        "",
        "── RECOMMENDED NEXT STEPS ──",
    ]
    for step in attending_output.get("recommended_next_steps", []):
        lines.append(f"  • {step}")

    lines += ["", "── DIFFERENTIAL DIAGNOSES ──"]
    for diff in attending_output.get("differential_diagnoses", []):
        lines.append(f"  • {diff}")

    if trials:
        lines += ["", "── RELEVANT CLINICAL TRIALS (ClinicalTrials.gov) ──"]
        for t in trials:
            if "error" not in t:
                lines.append(f"  [{t.get('nct_id')}] {t.get('title')} — {t.get('status')}")
                lines.append(f"    Phase: {t.get('phase')} | {t.get('summary', '')[:150]}...")

    if drug_safety:
        lines += ["", "── DRUG SAFETY (OpenFDA) ──"]
        for ds in drug_safety:
            if "error" not in ds:
                reactions = ", ".join(
                    r["reaction"] for r in ds.get("top_adverse_reactions", [])[:5]
                )
                lines.append(f"  {ds.get('drug')}: {reactions}")

    lines += ["", "=" * 70]
    report = "\n".join(lines)
    return {"final_report": report}


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

def route_after_human_review(state: DiagnosticState) -> str:
    if state.get("approved"):
        return "tools"
    if state.get("iteration_count", 0) >= MAX_HITL_ITERATIONS:
        # Force through after max revisions to prevent infinite loop
        return "tools"
    return "attending"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph():
    builder = StateGraph(DiagnosticState)

    builder.add_node("intake", intake_node)
    builder.add_node("rag_retrieval", rag_retrieval_node)
    builder.add_node("diagnostician_a", diagnostician_a_node)
    builder.add_node("diagnostician_b", diagnostician_b_node)
    builder.add_node("attending", attending_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("tools", tools_node)
    builder.add_node("report", report_node)

    # Linear edges
    builder.add_edge(START, "intake")
    builder.add_edge("intake", "rag_retrieval")

    # Fan-out: rag → [diag_a ‖ diag_b] in parallel
    builder.add_edge("rag_retrieval", "diagnostician_a")
    builder.add_edge("rag_retrieval", "diagnostician_b")

    # Fan-in: both diagnosticians must complete before attending
    builder.add_edge("diagnostician_a", "attending")
    builder.add_edge("diagnostician_b", "attending")

    builder.add_edge("attending", "human_review")

    # Conditional: approved → tools, rejected → attending (for revision)
    builder.add_conditional_edges(
        "human_review",
        route_after_human_review,
        {"tools": "tools", "attending": "attending"},
    )

    builder.add_edge("tools", "report")
    builder.add_edge("report", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


# Singleton graph instance
_graph = None


def get_graph():
    global _graph
    if _graph is None:
        _graph = build_graph()
    return _graph
