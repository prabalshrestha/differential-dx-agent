"""
Runtime RAG retrieval node for the LangGraph workflow.
"""
import json
from src.rag.build_vectorstore import load
from src.config import RAG_TOP_K

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = load()
    return _vectorstore


def _symptoms_to_query(structured_symptoms: dict) -> str:
    parts = []

    symptoms = structured_symptoms.get("symptoms", [])
    if symptoms:
        names = [s.get("name", "") for s in symptoms if s.get("name")]
        parts.append(", ".join(names))

    if structured_symptoms.get("age"):
        parts.append(f"age {structured_symptoms['age']}")

    if structured_symptoms.get("gender"):
        parts.append(structured_symptoms["gender"])

    if structured_symptoms.get("chief_complaint"):
        parts.append(structured_symptoms["chief_complaint"])

    if structured_symptoms.get("prior_diagnoses"):
        parts.append("prior: " + ", ".join(structured_symptoms["prior_diagnoses"]))

    return " ".join(parts) if parts else json.dumps(structured_symptoms)


def rag_retrieval_node(state: dict) -> dict:
    vs = _get_vectorstore()
    query = _symptoms_to_query(state.get("structured_symptoms", {}))

    docs = vs.similarity_search(query, k=RAG_TOP_K)
    chunks = [doc.page_content for doc in docs]

    return {"retrieved_chunks": chunks}
