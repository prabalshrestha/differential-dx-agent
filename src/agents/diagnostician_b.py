import json
import re
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import DIAGNOSTICIAN_MODEL, GOOGLE_API_KEY

SYSTEM_PROMPT = """You are a skeptical clinical consultant specializing in autoimmune and rheumatological disorders.

You receive:
1. Structured patient symptoms
2. The same retrieved medical literature
3. Diagnostician A's primary diagnosis (your peer's conclusion)

Your task: Challenge Diagnostician A. Find weaknesses in their reasoning and propose the most compelling ALTERNATIVE diagnosis.

Return ONLY a valid JSON object:
{
  "alternative_diagnosis": "...",
  "weaknesses_in_primary": ["criterion A's dx fails to explain...", "..."],
  "supporting_criteria_for_alternative": ["evidence from literature...", "..."],
  "confidence_level": "high|moderate|low",
  "reasoning": "detailed counter-argument...",
  "key_literature": ["brief citation or quote...", "..."]
}

Be intellectually rigorous. Your role is adversarial but evidence-based.
Do not include any text outside the JSON object."""


def diagnostician_b_node(state: dict) -> dict:
    llm = ChatGoogleGenerativeAI(
        model=DIAGNOSTICIAN_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.2,
    )

    symptoms_str = json.dumps(state.get("structured_symptoms", {}), indent=2)
    chunks_str = "\n\n---\n\n".join(state.get("retrieved_chunks", []))
    dx_a_str = json.dumps(state.get("diagnosis_a", {}), indent=2)

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"## Structured Patient Symptoms\n{symptoms_str}\n\n"
            f"## Retrieved Medical Literature\n{chunks_str}\n\n"
            f"## Diagnostician A's Primary Diagnosis\n{dx_a_str}\n\n"
            "Challenge this diagnosis and propose your alternative."
        )),
    ]

    response = llm.invoke(messages)
    content = response.content
    raw = (content if isinstance(content, str) else "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)).strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        diagnosis = json.loads(raw)
    except json.JSONDecodeError:
        diagnosis = {
            "alternative_diagnosis": "Unable to parse",
            "weaknesses_in_primary": [],
            "supporting_criteria_for_alternative": [],
            "confidence_level": "low",
            "reasoning": raw[:500],
            "key_literature": [],
        }

    return {"diagnosis_b": diagnosis}
