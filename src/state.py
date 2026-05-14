from typing import Optional, Annotated
from typing_extensions import TypedDict
import operator


def _keep_last(existing, new):
    """Reducer: keep the last non-None value written to a field."""
    return new if new is not None else existing


class StructuredSymptoms(TypedDict, total=False):
    symptoms: list[dict]
    age: Optional[str]
    gender: Optional[str]
    prior_diagnoses: list[str]
    current_medications: list[str]
    symptom_duration: Optional[str]
    chief_complaint: Optional[str]
    relevant_history: Optional[str]


class DiagnosisOutput(TypedDict, total=False):
    primary_diagnosis: str
    supporting_criteria: list[str]
    confidence_level: str
    reasoning: str
    recommended_labs: list[str]
    key_literature: list[str]


class SkepticOutput(TypedDict, total=False):
    alternative_diagnosis: str
    weaknesses_in_primary: list[str]
    supporting_criteria_for_alternative: list[str]
    confidence_level: str
    reasoning: str
    key_literature: list[str]


class AttendingOutput(TypedDict, total=False):
    final_diagnosis: str
    clinical_note: str
    reasoning: str
    recommended_next_steps: list[str]
    recommended_medications: list[str]
    differential_diagnoses: list[str]


class DiagnosticState(TypedDict, total=False):
    # Input
    patient_narrative: str

    # Intake agent output
    structured_symptoms: Optional[StructuredSymptoms]

    # RAG retrieval
    retrieved_chunks: list[str]

    # Parallel diagnostician outputs — each branch writes its own field
    diagnosis_a: Optional[DiagnosisOutput]
    diagnosis_b: Optional[SkepticOutput]

    # Attending agent output
    attending_output: Optional[AttendingOutput]
    clinical_note: str

    # HITL loop
    human_feedback: str
    approved: bool
    iteration_count: int

    # Tool outputs
    clinical_trials: list[dict]
    drug_safety: list[dict]

    # Final assembled report
    final_report: str
