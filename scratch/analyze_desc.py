"""
Deep analysis of description reuse and title-description coherence.
"""
import json
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_candidates.json"

with open(DATA_PATH, "r") as f:
    cands = json.load(f)

# ---- Description reuse analysis ----
desc_to_cands = defaultdict(list)
for c in cands:
    for job in c.get("career_history", []):
        desc = job.get("description", "")
        desc_to_cands[desc].append((c["candidate_id"], job.get("title")))

print("DESCRIPTION REUSE ANALYSIS:")
print("=" * 70)
for desc, usage in sorted(desc_to_cands.items(), key=lambda x: -len(x[1])):
    if len(usage) > 1:
        print(f"\nUsed {len(usage)} times: '{desc[:80]}...'")
        for cid, title in usage[:5]:
            print(f"  {cid} as {title}")
        if len(usage) > 5:
            print(f"  ... and {len(usage)-5} more")

# ---- Title vs description coherence ----
print("\n\n" + "=" * 70)
print("TITLE vs DESCRIPTION COHERENCE CHECK (template candidates)")
print("=" * 70)

for c in cands:
    cid = c["candidate_id"]
    summary = c.get("profile", {}).get("summary", "").lower()
    is_template = "marketing manager" in summary and "marketing" not in c.get("profile", {}).get("current_title", "").lower()
    
    if not is_template:
        continue
    
    mismatches = 0
    total = 0
    for job in c.get("career_history", []):
        title = job.get("title", "").lower()
        desc = job.get("description", "").lower()
        total += 1
        title_words = set(title.replace("-", " ").split())
        match = any(tw in desc for tw in title_words if len(tw) > 3)
        if not match:
            mismatches += 1
    
    if mismatches == total and total > 0:
        print(f"  {cid}: ALL {total} job descriptions mismatch their titles")
