import json
import re
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config import DIAGNOSTICIAN_MODEL, GOOGLE_API_KEY

SYSTEM_PROMPT = """You are a clinical diagnostician specializing in autoimmune and rheumatological disorders.

You receive:
1. Structured patient symptoms
2. Relevant excerpts from peer-reviewed medical literature

Your task: Propose the PRIMARY diagnosis that best explains the patient's full presentation.

Return ONLY a valid JSON object:
{
  "primary_diagnosis": "...",
  "supporting_criteria": ["criterion 1 from literature...", "..."],
  "confidence_level": "high|moderate|low",
  "reasoning": "detailed clinical reasoning...",
  "recommended_labs": ["ANA panel", "..."],
  "key_literature": ["brief citation or quote from retrieved chunk...", "..."]
}

Base your supporting criteria on the retrieved literature. Be specific about which criteria are met.
Do not include any text outside the JSON object."""


def diagnostician_a_node(state: dict) -> dict:
    llm = ChatGoogleGenerativeAI(
        model=DIAGNOSTICIAN_MODEL,
        google_api_key=GOOGLE_API_KEY,
        temperature=0.1,
    )

    symptoms_str = json.dumps(state.get("structured_symptoms", {}), indent=2)
    chunks_str = "\n\n---\n\n".join(state.get("retrieved_chunks", []))

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=(
            f"## Structured Patient Symptoms\n{symptoms_str}\n\n"
            f"## Retrieved Medical Literature\n{chunks_str}\n\n"
            "Propose your primary diagnosis."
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
            "primary_diagnosis": "Unable to parse",
            "supporting_criteria": [],
            "confidence_level": "low",
            "reasoning": raw[:500],
            "recommended_labs": [],
            "key_literature": [],
        }

    return {"diagnosis_a": diagnosis}
