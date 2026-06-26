import os
import sys
import argparse
import time
T_ABSOLUTE_START = time.time()
from pathlib import Path
import pandas as pd

# Add src/ folder to Python system path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

try:
    from src.layer7_retrieve import retrieve_candidates
    from src.layer8_score import score_candidates
    from src.layer9_rerank import rerank_candidates
    from src.layer10_reason import generate_reasonings
except ImportError:
    from layer7_retrieve import retrieve_candidates
    from layer8_score import score_candidates
    from layer9_rerank import rerank_candidates
    from layer10_reason import generate_reasonings


def main():
    sys.stdout.reconfigure(line_buffering=True)
    print("=" * 60)
    print(" Redrob AI Candidate Ranking Pipeline")
    print("=" * 60)

    parser = argparse.ArgumentParser(description="End-to-End Candidate Ranking")
    parser.add_argument("--candidates", required=True, help="Path to input candidates.jsonl file")
    parser.add_argument("--out", required=True, help="Path to write the final ranking CSV file")
    args = parser.parse_args()

    t_start = time.time()

    print("\n--- [STAGE 1] Semantic Retrieval & Dealbreaker Filtering ---")
    try:
        t0 = time.time()
        survivors = retrieve_candidates(top_k=2000)
        t_retrieval = time.time() - t0
    except Exception as e:
        print(f"[ERROR] Stage 1 Retrieval failed: {e}", file=sys.stderr)
        sys.exit(1)

    if not survivors:
        print("[ERROR] No candidates survived the retrieval stage.", file=sys.stderr)
        sys.exit(1)

    print("\n--- [STAGE 2] GBDT Score Re-ranking ---")
    try:
        t0 = time.time()
        survivor_ids = [cid for cid, _ in survivors]
        gbdt_ranked = score_candidates(survivor_ids, top_n=1000)
        t_scoring = time.time() - t0
    except Exception as e:
        print(f"[ERROR] Stage 2 GBDT scoring failed: {e}", file=sys.stderr)
        sys.exit(1)

    if not gbdt_ranked:
        print("[ERROR] No candidates scored by GBDT.", file=sys.stderr)
        sys.exit(1)

    print("\n--- [STAGE 3] Cross-Encoder Re-ranking & Rank Fusion ---")
    try:
        t0 = time.time()
        final_rankings, details = rerank_candidates(
            gbdt_ranked, k=60, w_gbdt=0.8, w_semantic=0.2, jsonl_path=Path(args.candidates)
        )
        t_reranking = time.time() - t0
    except Exception as e:
        print(f"[ERROR] Stage 3 Cross-Encoder re-ranking failed: {e}", file=sys.stderr)
        sys.exit(1)

    print("\n--- [STAGE 4] Factual Reason Generation ---")
    try:
        t0 = time.time()
        top_100_ids = [cid for cid, _, _, _ in final_rankings[:100]]
        reasonings = generate_reasonings(top_100_ids, jsonl_path=Path(args.candidates))
        t_reasoning = time.time() - t0
    except Exception as e:
        print(f"[WARN] Stage 4 reasoning generation failed: {e}. Continuing without reasoning.")
        reasonings = {}
        t_reasoning = 0.0

    print("\n--- [STAGE 5] Saving Final Ranked Output ---")
    try:
        t0 = time.time()
        final_rankings = final_rankings[:100]
        rrf_vals = [x[1] for x in final_rankings]
        min_rrf, max_rrf = min(rrf_vals), max(rrf_vals)
        diff_rrf = max_rrf - min_rrf if max_rrf > min_rrf else 1.0

        rows = []
        for rank, (cid, rrf_score, lgb_score, ce_score) in enumerate(final_rankings, 1):
            # Scale RRF score to range [0.40, 0.99]
            scaled_score = 0.40 + (rrf_score - min_rrf) / diff_rrf * (0.99 - 0.40)
            rows.append({
                "candidate_id": cid,
                "rank": rank,
                "score": round(scaled_score, 6),
                "reasoning": reasonings.get(cid, "")
            })

        df_out = pd.DataFrame(rows)
        df_out = df_out[["candidate_id", "rank", "score", "reasoning"]]
        
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_out.to_csv(out_path, index=False)
        t_saving = time.time() - t0
        print(f"[SAVE] Output saved successfully: {out_path}")
    except Exception as e:
        print(f"[ERROR] Output saving failed: {e}", file=sys.stderr)
        sys.exit(1)

    t_total = time.time() - T_ABSOLUTE_START
    t_imports = t_start - T_ABSOLUTE_START

    print("\n" + "=" * 60)
    print(" Online Query Serving Pipeline Latency Profile:")
    print("=" * 60)
    print(f" Model Loading & Imports  : {t_imports:6.3f}s ({t_imports/t_total*100:5.1f}%)")
    print(f" Layer 7 (FAISS + Filter) : {t_retrieval:6.3f}s ({t_retrieval/t_total*100:5.1f}%)")
    print(f" Layer 8 (GBDT Scoring)   : {t_scoring:6.3f}s ({t_scoring/t_total*100:5.1f}%)")
    print(f" Layer 9 (Cross-Encoder)  : {t_reranking:6.3f}s ({t_reranking/t_total*100:5.1f}%)")
    print(f" Layer 10 (Reasoning)     : {t_reasoning:6.3f}s ({t_reasoning/t_total*100:5.1f}%)")
    print(f" I/O Ingestion & Saving   : {t_saving:6.3f}s ({t_saving/t_total*100:5.1f}%)")
    print("-" * 60)
    print(f" Total Serving Latency    : {t_total:6.3f}s (Budget: 300.0s)")
    print("=" * 60)
    print("\nSuccessfully completed E2E ranking.")

if __name__ == "__main__":
    main()
