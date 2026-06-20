import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import faiss

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FAISS_INDEX_PATH = PROJECT_ROOT / "artifact" / "faiss.index"
CANDIDATE_IDS_PATH = PROJECT_ROOT / "artifact" / "candidate_ids.json"
JD_QUERY_EMB_PATH = PROJECT_ROOT / "artifact" / "jd_query_embedding.npy"
FEATURES_PARQUET_PATH = PROJECT_ROOT / "candidate_features.parquet"

def load_dealbreakers_blacklist(parquet_path: Path) -> set:
    """Reads features Parquet and builds a mask of candidate IDs with target_relevance_tier == 0."""
    t0 = time.time()
    if not parquet_path.exists():
        print(f"[ERROR] Features Parquet not found: {parquet_path}", file=sys.stderr)
        return set()

    df = pd.read_parquet(parquet_path, columns=["candidate_id", "target_relevance_tier"])
    blacklist = set(df[df["target_relevance_tier"] == 0]["candidate_id"].tolist())
    print(f"[INFO] Loaded dealbreaker blacklist in {time.time() - t0:.3f}s: {len(blacklist):,} candidates masked.")
    return blacklist

def retrieve_candidates(top_k=2000) -> list[tuple[str, float]]:
    """Retrieves candidates from FAISS index and filters out dealbreakers."""
    t0 = time.time()

    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(f"FAISS index not found: {FAISS_INDEX_PATH}")
    if not CANDIDATE_IDS_PATH.exists():
        raise FileNotFoundError(f"Candidate IDs mapping not found: {CANDIDATE_IDS_PATH}")
    if not JD_QUERY_EMB_PATH.exists():
        raise FileNotFoundError(f"JD query embedding not found: {JD_QUERY_EMBEDDINGS_PATH}")

    print("[INFO] Loading retrieval artifacts...")
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    with open(CANDIDATE_IDS_PATH, "r", encoding="utf-8") as f:
        candidate_ids = json.load(f)
    jd_query_embedding = np.load(JD_QUERY_EMB_PATH)

    blacklist = load_dealbreakers_blacklist(FEATURES_PARQUET_PATH)

    query_vector = jd_query_embedding.astype('float32')
    if query_vector.ndim == 1:
        query_vector = np.expand_dims(query_vector, axis=0)

    print(f"[INFO] Querying FAISS index (ntotal={index.ntotal}, d={index.d}) for top 50,000 matches...")
    similarities, indices = index.search(query_vector, k=50000)

    sorted_indices = indices[0]
    sorted_sims = similarities[0]

    survivors = []
    for idx, sim in zip(sorted_indices, sorted_sims):

        if idx < 0 or idx >= len(candidate_ids):
            continue
        cid = candidate_ids[idx]
        if cid not in blacklist:
            survivors.append((cid, float(sim)))
            if len(survivors) == top_k:
                break

    elapsed = time.time() - t0
    print(f"[INFO] Retrieval complete in {elapsed:.3f}s: retrieved {len(survivors)} survivors (requested top {top_k}).")
    return survivors

def main():
    print("=" * 60)
    print(" Layer 7 - Stage 1 Retrieval (FAISS)")
    print("=" * 60)
    try:
        survivors = retrieve_candidates(2000)
        if survivors:
            print(f"Top 5 retrieved: {survivors[:5]}")
    except Exception as e:
        print(f"[ERROR] Retrieval failed: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
