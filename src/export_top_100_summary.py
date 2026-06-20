import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_PATH = PROJECT_ROOT / "outputs" / "submission.csv"
CANDIDATES_JSONL_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
OUTPUT_SUMMARY_JSON_PATH = PROJECT_ROOT / "outputs" / "top_100_summary.json"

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

    print("[INFO] Loading candidate records from candidates.jsonl...")
    with open(CANDIDATES_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in needed_ids:
                cands_map[cid] = cand
                if len(cands_map) == len(needed_ids):
                    break

    summary_candidates = []
    for cid in candidate_ids:
        if cid in cands_map:
            cand = cands_map[cid]
            profile = cand.get("profile") or {}
            signals = cand.get("redrob_signals") or {}
            skills = [s.get("name") if isinstance(s, dict) else s for s in cand.get("skills", [])]

            summary_candidates.append({
                "rank": id_to_meta[cid]["rank"],
                "score": id_to_meta[cid]["score"],
                "candidate_id": cid,
                "anonymized_name": profile.get("anonymized_name", ""),
                "headline": profile.get("headline", ""),
                "current_company": profile.get("current_company", ""),
                "current_company_size": profile.get("current_company_size", ""),
                "years_of_experience": profile.get("years_of_experience"),
                "github_activity_score": signals.get("github_activity_score"),
                "top_skills": skills[:8],
                "summary": profile.get("summary", "")
            })

    OUTPUT_SUMMARY_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(summary_candidates, f, indent=2, ensure_ascii=False)

    print(f"[SAVE] Successfully saved simplified top 100 summary to: {OUTPUT_SUMMARY_JSON_PATH}")

if __name__ == "__main__":
    main()
