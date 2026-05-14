import json
import re
from langchain_core.messages import SystemMessage, HumanMessage
from src.config import (
    INTAKE_MODEL, INTAKE_PROVIDER, OLLAMA_MODEL, OLLAMA_BASE_URL, GOOGLE_API_KEY
)

SYSTEM_PROMPT = """You are a medical intake specialist. Parse the patient narrative and extract structured clinical information.

Return ONLY a valid JSON object with these fields:
{
  "symptoms": [{"name": "...", "duration": "...", "severity": "mild|moderate|severe"}],
  "age": "...",
  "gender": "...",
  "prior_diagnoses": ["..."],
  "current_medications": ["..."],
  "symptom_duration": "...",
  "chief_complaint": "...",
  "relevant_history": "..."
}

Use null for missing fields. Do not include any text outside the JSON object."""


def _build_llm():
    if INTAKE_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(model=OLLAMA_MODEL, base_url=OLLAMA_BASE_URL, temperature=0)
    else:
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=INTAKE_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0,
        )


def intake_node(state: dict) -> dict:
    llm = _build_llm()
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"Patient narrative:\n\n{state['patient_narrative']}"),
    ]
    response = llm.invoke(messages)
    content = response.content
    raw = (content if isinstance(content, str) else "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)).strip()

    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        structured = json.loads(raw)
    except json.JSONDecodeError:
        # Fallback: extract symptoms as plain text
        structured = {
            "symptoms": [{"name": raw[:200], "duration": "unknown", "severity": "unknown"}],
            "chief_complaint": state["patient_narrative"][:200],
        }

    return {"structured_symptoms": structured}
