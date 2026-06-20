import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_PATH = PROJECT_ROOT / "outputs" / "submission.csv"
CANDIDATES_JSONL_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
OUTPUT_JSON_PATH = PROJECT_ROOT / "outputs" / "top_100_candidates.json"

def main():
    if not SUBMISSION_PATH.exists():
        print(f"Error: submission.csv not found at {SUBMISSION_PATH}")
        return
    if not CANDIDATES_JSONL_PATH.exists():
        print(f"Error: candidates.jsonl not found at {CANDIDATES_JSONL_PATH}")
        return

    df = pd.read_csv(SUBMISSION_PATH)
    candidate_ids = df["candidate_id"].tolist()
    id_to_meta = {
        row["candidate_id"]: {"rank": int(row["rank"]), "score": float(row["score"])}
        for _, row in df.iterrows()
    }

    needed_ids = set(candidate_ids)
    cands_map = {}

    print("[INFO] Loading full candidate records from candidates.jsonl...")
    with open(CANDIDATES_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in needed_ids:
                cands_map[cid] = cand
                if len(cands_map) == len(needed_ids):
                    break

    ranked_candidates = []
    for cid in candidate_ids:
        if cid in cands_map:
            cand_record = cands_map[cid]

            cand_record["_final_rank"] = id_to_meta[cid]["rank"]
            cand_record["_final_score"] = id_to_meta[cid]["score"]
            ranked_candidates.append(cand_record)

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(ranked_candidates, f, indent=2, ensure_ascii=False)

    print(f"[SAVE] Successfully saved top 100 candidate JSON records to: {OUTPUT_JSON_PATH}")
    print(f"[SAVE] Exported file size: {OUTPUT_JSON_PATH.stat().st_size:,} bytes")

if __name__ == "__main__":
    main()
