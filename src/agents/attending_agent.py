import json
import re
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import ATTENDING_MODEL, GOOGLE_API_KEY

SYSTEM_PROMPT = """You are the senior attending physician responsible for resolving a diagnostic debate and authoring the final clinical note.

You receive:
1. Structured patient symptoms
2. Diagnostician A's primary diagnosis with supporting evidence
3. Diagnostician B's skeptical counter-argument and alternative diagnosis
4. Retrieved medical literature

Your task: Synthesize both arguments into a single, defensible clinical note.

Return ONLY a valid JSON object:
{
  "final_diagnosis": "...",
  "clinical_note": "Full SOAP-format clinical note here...",
  "reasoning": "Why you favored one argument over the other...",
  "recommended_next_steps": ["lab 1", "imaging 1", "referral 1", "..."],
  "recommended_medications": ["drug 1 (if applicable)", "..."],
  "differential_diagnoses": ["alternative 1 — brief rationale", "..."]
}

The clinical_note must be professional, structured as SOAP (Subjective, Objective, Assessment, Plan).
Do not include any text outside the JSON object."""

REVISION_PROMPT = """The reviewing physician has rejected your draft and provided the following feedback:

{feedback}

Please revise the clinical note addressing all points raised. Return the same JSON structure."""


def attending_node(state: dict) -> dict:
    llm = ChatGoogleGenerativeAI(
        model=ATTENDING_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.1,
    )

    symptoms_str = json.dumps(state.get("structured_symptoms", {}), indent=2)
    dx_a_str = json.dumps(state.get("diagnosis_a", {}), indent=2)
    dx_b_str = json.dumps(state.get("diagnosis_b", {}), indent=2)
    chunks_str = "\n\n---\n\n".join(state.get("retrieved_chunks", []))
    feedback = state.get("human_feedback", "")

    base_content = (
        f"## Patient Symptoms\n{symptoms_str}\n\n"
        f"## Diagnostician A — Primary Hypothesis\n{dx_a_str}\n\n"
        f"## Diagnostician B — Skeptic / Alternative\n{dx_b_str}\n\n"
        f"## Retrieved Medical Literature\n{chunks_str}"
    )

    if feedback:
        base_content += f"\n\n## Doctor's Feedback on Previous Draft\n{feedback}"
        instruction = "Revise the clinical note addressing all feedback points."
    else:
        instruction = "Draft the clinical note."

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"{base_content}\n\n{instruction}"),
    ]

    response = llm.invoke(messages)
    content = response.content
    raw = (content if isinstance(content, str) else "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        output = json.loads(raw)
    except json.JSONDecodeError:
        output = {
            "final_diagnosis": "Parse error",
            "clinical_note": raw[:1000],
            "reasoning": "",
            "recommended_next_steps": [],
            "recommended_medications": [],
            "differential_diagnoses": [],
        }

    return {
        "attending_output": output,
        "clinical_note": output.get("clinical_note", ""),
        "human_feedback": "",   # clear previous feedback after revision
    }
