import json
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_PATH = PROJECT_ROOT / "outputs" / "submission.csv"
CANDIDATES_JSONL_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"

def main():
    if not SUBMISSION_PATH.exists():
        print(f"Error: submission.csv not found at {SUBMISSION_PATH}")
        return
    if not CANDIDATES_JSONL_PATH.exists():
        print(f"Error: candidates.jsonl not found at {CANDIDATES_JSONL_PATH}")
        return

    df = pd.read_csv(SUBMISSION_PATH)

    target_ranks = {1: 0, 2: 1, 50: 49, 51: 50, 99: 98, 100: 99}
    target_ids = {rank: df.iloc[idx]["candidate_id"] for rank, idx in target_ranks.items()}
    cands_scores = {rank: df.iloc[idx]["score"] for rank, idx in target_ranks.items()}

    cands_data = {}
    needed_ids = set(target_ids.values())

    print(f"[INFO] Loading profiles from candidates.jsonl...")
    with open(CANDIDATES_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in needed_ids:
                cands_data[cid] = cand
                if len(cands_data) == len(needed_ids):
                    break

    print("\n" + "=" * 80)
    print(" Detailed Candidate Profiling Analysis by Rank Position:")
    print("=" * 80 + "\n")

    for rank in sorted(target_ranks.keys()):
        cid = target_ids[rank]
        if cid not in cands_data:
            print(f"Rank {rank} | ID: {cid} | Score: {cands_scores[rank]:.6f} - Profile not found.")
            continue

        cand = cands_data[cid]
        profile = cand.get("profile") or {}
        signals = cand.get("redrob_signals") or {}

        name = profile.get("anonymized_name") or "Anonymized"
        headline = profile.get("headline") or "No Headline"
        exp = profile.get("years_of_experience")
        industry = profile.get("current_industry") or "Unknown"
        location = profile.get("location") or "Unknown"
        country = profile.get("country") or "Unknown"

        skills = [s.get("name") if isinstance(s, dict) else s for s in cand.get("skills", [])]
        notice = signals.get("notice_period_days")
        resp_rate = signals.get("recruiter_response_rate")

        summary = profile.get("summary") or "No Summary available"

        print(f"Rank {rank:03d} | ID: {cid} | Normalized RRF Score: {cands_scores[rank]:.6f}")
        print(f"Name: {name} | Title/Headline: {headline}")
        print(f"Experience: {exp} years | Industry: {industry}")
        print(f"Location: {location}, {country} | Notice Period: {notice} days | Recruiter Response: {resp_rate:.2f}")
        print(f"Skills matched: {skills[:8]}")
        print(f"Summary: {summary[:300]}...")
        print("-" * 80 + "\n")

if __name__ == "__main__":
    main()
