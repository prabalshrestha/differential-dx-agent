"""
OpenFDA Drug Adverse Events API tool.
Fetches known adverse event profiles for recommended medications.
No API key required.
"""
import re
import httpx
from langchain_core.tools import tool

OPENFDA_URL = "https://api.fda.gov/drug/event.json"


@tool
def get_drug_adverse_events(drug_name: str, max_results: int = 5) -> list[dict]:
    """
    Query the OpenFDA API for adverse drug events associated with a medication.
    Returns a list of the most commonly reported adverse reactions.
    """
    params = {
        "search": f'patient.drug.medicinalproduct:"{drug_name}"',
        "count": "patient.reaction.reactionmeddrapt.exact",
        "limit": max_results,
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(OPENFDA_URL, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            return [{"drug": drug_name, "error": "No adverse event data found for this drug"}]
        return [{"drug": drug_name, "error": f"OpenFDA API error: {str(e)}"}]
    except httpx.HTTPError as e:
        return [{"drug": drug_name, "error": f"Network error: {str(e)}"}]

    results_raw = data.get("results", [])
    reactions = [
        {"reaction": r.get("term", "unknown"), "count": r.get("count", 0)}
        for r in results_raw
    ]

    return [{"drug": drug_name, "top_adverse_reactions": reactions}]


def _clean_drug_name(drug: str) -> str:
    """Strip parenthetical notes and extra whitespace from LLM-generated drug names."""
    cleaned = re.sub(r"\s*\(.*?\)", "", drug)
    cleaned = re.sub(r"\s*\[.*?\]", "", cleaned)
    return cleaned.strip().rstrip(".,;")


def run_drug_safety_check(medications: list[str]) -> list[dict]:
    """Check adverse events for each medication in the list."""
    results = []
    for drug in medications:
        if not drug or not drug.strip():
            continue
        clean = _clean_drug_name(drug)
        result = get_drug_adverse_events.invoke({"drug_name": clean, "max_results": 5})
        # Preserve the original label for display while using the cleaned name for lookup
        for entry in result:
            entry.setdefault("drug_label", drug.strip())
        results.extend(result)
    return results
