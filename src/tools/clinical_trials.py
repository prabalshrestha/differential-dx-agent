"""
ClinicalTrials.gov v2 REST API tool.
Searches for active/recruiting trials matching a diagnosis condition.
No API key required.
"""
import httpx
from langchain_core.tools import tool

CLINICAL_TRIALS_URL = "https://clinicaltrials.gov/api/v2/studies"


@tool
def search_clinical_trials(condition: str, max_results: int = 5) -> list[dict]:
    """
    Search ClinicalTrials.gov for active recruiting trials for a given medical condition.
    Returns a list of trial summaries including NCT ID, title, phase, and status.
    """
    params = {
        "query.cond": condition,
        "filter.overallStatus": "RECRUITING",
        "pageSize": max_results,
        "fields": "NCTId,BriefTitle,Phase,OverallStatus,BriefSummary,EligibilityCriteria",
        "format": "json",
    }

    try:
        with httpx.Client(timeout=15.0) as client:
            response = client.get(CLINICAL_TRIALS_URL, params=params)
            response.raise_for_status()
            data = response.json()
    except httpx.HTTPError as e:
        return [{"error": f"ClinicalTrials.gov API error: {str(e)}"}]

    studies = data.get("studies", [])
    results = []
    for study in studies:
        proto = study.get("protocolSection", {})
        id_module = proto.get("identificationModule", {})
        status_module = proto.get("statusModule", {})
        desc_module = proto.get("descriptionModule", {})
        design_module = proto.get("designModule", {})

        results.append({
            "nct_id": id_module.get("nctId", "N/A"),
            "title": id_module.get("briefTitle", "N/A"),
            "status": status_module.get("overallStatus", "N/A"),
            "phase": design_module.get("phases", ["N/A"]),
            "summary": desc_module.get("briefSummary", "N/A")[:300],
        })

    return results


def run_clinical_trials_search(diagnosis: str) -> list[dict]:
    """Wrapper for direct invocation (not via agent tool call)."""
    return search_clinical_trials.invoke({"condition": diagnosis, "max_results": 5})
