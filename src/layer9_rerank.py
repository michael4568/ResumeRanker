import os
import sys
import json
import time
from pathlib import Path
import numpy as np

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

from sentence_transformers import SentenceTransformer, util

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CANDIDATES_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
PARSED_JD_PATH = PROJECT_ROOT / "artifact" / "redrob_parsed_jd.json"
MODEL_NAME = "all-MiniLM-L6-v2"

def load_candidate_summaries_and_details(jsonl_path: Path, candidate_ids: list[str]) -> tuple[dict[str, str], dict[str, dict]]:
    """Scans candidates JSONL and extracts summaries & profile details (name, title) for the candidate IDs."""
    t0 = time.time()
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Candidates JSONL not found: {jsonl_path}")

    needed_ids = set(candidate_ids)
    summaries = {}
    details = {}

    print(f"[INFO] Scanning candidates JSONL for {len(needed_ids)} profiles...")
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in needed_ids:
                profile = cand.get("profile") or {}
                headline = profile.get("headline") or ""
                summary = profile.get("summary") or ""
                name = profile.get("anonymized_name") or "Anonymized Candidate"
                title = profile.get("current_title") or "Software Engineer"

                text = f"{headline}. {summary}".strip()
                if not text:
                    text = "No profile text available."
                summaries[cid] = text
                details[cid] = {
                    "name": name,
                    "current_title": title
                }
                if len(summaries) == len(needed_ids):
                    break

    print(f"[INFO] Loaded candidate profiles and details in {time.time() - t0:.3f}s.")
    return summaries, details

def construct_jd_query(parsed_jd_path: Path) -> str:
    """Constructs an optimized query description of the ideal Senior AI Engineer persona."""
    return (
        "Hands-on Senior AI Engineer for founding team who has consistently written and deployed "
        "production code to real users in the last 18 months (not an academic researcher or architecture-only lead), "
        "with 6-8 years of total experience, of which 4-5 are in applied ML/AI roles at product companies "
        "(not outsourcing/consulting services), demonstrating stable tenure (seeking 3+ years commitment). "
        "A systems-oriented thinker (not a framework enthusiast) who has shipped at least one end-to-end "
        "ranking, search, or recommendation system to real users at scale, possessing deep technical depth "
        "in NLP, information retrieval, and ranking before the LLM era (rather than computer vision, speech, "
        "or simple API wrappers). Builds and operates production embeddings-based retrieval, vector search, "
        "and hybrid search systems (handling embedding drift, index refresh, and retrieval-quality regression). "
        "Writes clean, high-quality production Python code with visible external validation (contributions, talks, "
        "open source), and has hands-on experience designing evaluation frameworks (NDCG, MRR, MAP, offline-to-online "
        "correlation, and A/B test interpretation). Holds strong, defensible opinions on retrieval (hybrid vs dense), "
        "evaluation (offline vs online), and LLM integration (fine-tuning vs prompting) based on systems actually built. "
        "A product-minded builder who thrives in unstructured, fast-evolving startup environments (rather than "
        "corporate ladders), communicates clearly in writing (comfortable async-first), disagrees openly, and decides quickly. "
        "Located in or willing to work in Pune or Noida, India."
    )

def rerank_candidates(top_100_candidates: list[tuple[str, float]], k=60, w_gbdt=0.8, w_semantic=0.2) -> tuple[list[tuple[str, float, float, float]], dict[str, dict]]:
    """
    Reranks candidates using a PyTorch Bi-Encoder in offline mode and 
    aggregates rankings using weighted Reciprocal Rank Fusion (RRF) with parameter k.
    Returns (final_rankings, candidate_details).
    """
    t0 = time.time()
    if not top_100_candidates:
        print("[WARN] Received empty list for re-ranking.")
        return [], {}

    candidate_ids = [cid for cid, _ in top_100_candidates]

    summaries, details = load_candidate_summaries_and_details(RAW_CANDIDATES_PATH, candidate_ids)
    jd_query = construct_jd_query(PARSED_JD_PATH)
    print(f"[INFO] Using semantic similarity query: \"{jd_query}\"")

    print(f"[INFO] Loading cached SentenceTransformer model: {MODEL_NAME} (Offline Mode)...")
    model = SentenceTransformer(MODEL_NAME)

    cids_ordered = []
    cand_texts = []
    for cid in candidate_ids:
        if cid in summaries:
            cids_ordered.append(cid)
            cand_texts.append(summaries[cid])

    print(f"[INFO] Encoding query and {len(cand_texts)} summaries offline on CPU...")

    query_emb = model.encode(jd_query, convert_to_tensor=True, show_progress_bar=False)
    cand_embs = model.encode(cand_texts, convert_to_tensor=True, show_progress_bar=False)

    cos_sims = util.cos_sim(query_emb, cand_embs).squeeze(0).cpu().numpy().tolist()
    if isinstance(cos_sims, float):
        cos_sims = [cos_sims]

    semantic_score_map = dict(zip(cids_ordered, cos_sims))

    gbdt_ranks = {cid: r for r, (cid, _) in enumerate(top_100_candidates, 1)}

    semantic_sorted = sorted(semantic_score_map.items(), key=lambda x: x[1], reverse=True)
    semantic_ranks = {cid: r for r, (cid, _) in enumerate(semantic_sorted, 1)}

    final_rankings = []
    for cid, lgb_score in top_100_candidates:
        if cid not in semantic_score_map:
            continue
        semantic_score = semantic_score_map[cid]

        rrf_score = w_gbdt * (1.0 / (k + gbdt_ranks[cid])) + w_semantic * (1.0 / (k + semantic_ranks[cid]))
        final_rankings.append((cid, rrf_score, lgb_score, semantic_score))

    final_rankings.sort(key=lambda x: x[1], reverse=True)

    elapsed = time.time() - t0
    print(f"[INFO] Semantic similarity re-ranking complete in {elapsed:.3f}s (Weighted RRF applied: GBDT={w_gbdt}, Semantic={w_semantic}).")
    return final_rankings, details

def main():
    print("=" * 60)
    print(" Layer 9 - Precision Re-ranking (Offline Semantic)")
    print("=" * 60)
    test_candidates = [("CAND_0000001", 3.5), ("CAND_0000002", 2.1)]
    try:
        results, details = rerank_candidates(test_candidates)
        print(f"Reranking results: {results}")
        print(f"Details: {details}")
    except Exception as e:
        print(f"[ERROR] Reranking failed: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
