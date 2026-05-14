"""
Fetch medical literature from NCBI PubMed via Entrez E-utilities.
Run once via scripts/build_corpus.py to populate data/corpus/.
"""
import os
import time
from Bio import Entrez
from src.config import ENTREZ_EMAIL, CORPUS_DIR

Entrez.email = ENTREZ_EMAIL

SEARCH_QUERIES = [
    # SLE diagnosis and classification
    "Systemic Lupus Erythematosus diagnosis classification criteria ACR EULAR",
    "SLE differential diagnosis rheumatoid arthritis overlap",
    # RA diagnosis and classification
    "Rheumatoid Arthritis diagnosis classification criteria 2010",
    "Rheumatoid Arthritis early diagnosis biomarkers anti-CCP",
    # Overlapping symptoms / differential diagnosis
    "autoimmune disease differential diagnosis joint pain fatigue rash",
    "SLE RA distinction serology ANA anti-dsDNA RF",
    # Pathophysiology
    "Systemic Lupus Erythematosus pathophysiology immune complex",
    "Rheumatoid Arthritis pathophysiology synovitis cytokines",
    # Treatment overview
    "SLE treatment hydroxychloroquine immunosuppression guidelines",
    "Rheumatoid Arthritis treatment DMARDs biologics guidelines",
]

MAX_RESULTS_PER_QUERY = 2  # 2 abstracts × 10 queries = ~20 documents


def fetch_abstracts(query: str, max_results: int = MAX_RESULTS_PER_QUERY) -> list[dict]:
    handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results, sort="relevance")
    record = Entrez.read(handle)
    handle.close()

    ids = record["IdList"]
    if not ids:
        return []

    handle = Entrez.efetch(db="pubmed", id=",".join(ids), rettype="abstract", retmode="xml")
    records = Entrez.read(handle)
    handle.close()

    results = []
    for article in records["PubmedArticle"]:
        try:
            medline = article["MedlineCitation"]
            art = medline["Article"]
            title = str(art["ArticleTitle"])
            abstract_texts = art.get("Abstract", {}).get("AbstractText", [])
            abstract = " ".join(str(t) for t in abstract_texts)
            pmid = str(medline["PMID"])
            results.append({"pmid": pmid, "title": title, "abstract": abstract})
        except (KeyError, IndexError):
            continue
    return results


def save_corpus():
    os.makedirs(CORPUS_DIR, exist_ok=True)
    seen_pmids = set()
    file_index = 0

    for query in SEARCH_QUERIES:
        print(f"Fetching: {query[:60]}...")
        try:
            articles = fetch_abstracts(query)
        except Exception as e:
            print(f"  Error: {e}")
            articles = []

        for art in articles:
            pmid = art["pmid"]
            if pmid in seen_pmids:
                continue
            seen_pmids.add(pmid)

            text = f"Title: {art['title']}\n\nAbstract: {art['abstract']}\n\nPMID: {pmid}"
            path = os.path.join(CORPUS_DIR, f"pubmed_{file_index:03d}_{pmid}.txt")
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            file_index += 1

        time.sleep(0.4)  # NCBI rate limit: max 3 requests/sec without API key

    print(f"\nSaved {file_index} documents to {CORPUS_DIR}")
    return file_index
