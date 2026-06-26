"""Quick test: generate reasonings for 5 candidates and verify quality."""
import sys, time
sys.path.insert(0, '.')

from src.layer10_reason import generate_reasonings, load_candidate_details

# Test with first 5 candidates from the ranking
test_ids = ['CAND_0008295', 'CAND_0002025', 'CAND_0077337', 'CAND_0081846', 'CAND_0024990']

print("=== Candidate Data ===")
details = load_candidate_details(test_ids)
for cid in test_ids:
    d = details[cid]
    print(f"{cid}: {d['name']} | {d['company']} | {d.get('yoe')} yrs | skills={d.get('skills', [])[:4]}")
print()

print("=== Generating Reasonings ===")
t0 = time.time()
reasons = generate_reasonings(test_ids)
elapsed = time.time() - t0
print(f"\n=== Results ({elapsed:.1f}s) ===")
for cid in test_ids:
    print(f"  {cid}: {reasons.get(cid, 'MISSING')}")
    print()

# Check for common issues
print("=== Quality Checks ===")
for cid in test_ids:
    r = reasons.get(cid, '')
    issues = []
    if not r.endswith('.'):
        issues.append("NO PERIOD ENDING")
    if len(r) < 20:
        issues.append("TOO SHORT")
    if len(r) > 200:
        issues.append("TOO LONG")
    d = details[cid]
    # Check if actual company is mentioned
    if d['company'].lower() not in r.lower():
        issues.append(f"MISSING COMPANY ({d['company']})")
    print(f"  {cid}: {'OK' if not issues else ', '.join(issues)}")
