"""Quick test: run the new score_candidate against sample_candidates.json"""
import json, sys
sys.path.insert(0, "src")
from layer4_static import score_candidate

with open("data/sample_candidates.json", "r") as f:
    cands = json.load(f)

blacklisted = []
clean = []

for c in cands:
    score, breakdown = score_candidate(c)
    cid = c["candidate_id"]
    if score >= 0.40:
        blacklisted.append((cid, round(score, 2), list(breakdown.keys())))
    else:
        clean.append((cid, round(score, 2), list(breakdown.keys())))

print(f"BLACKLISTED: {len(blacklisted)} / {len(cands)}")
print("-" * 70)
for cid, score, reasons in sorted(blacklisted, key=lambda x: -x[1]):
    print(f"  {cid}: score={score}  reasons={reasons}")

print(f"\nCLEAN: {len(clean)} / {len(cands)}")
print("-" * 70)
for cid, score, reasons in sorted(clean, key=lambda x: -x[1]):
    print(f"  {cid}: score={score}  reasons={reasons}")
