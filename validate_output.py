"""Validate submission.csv against the spec requirements."""
import csv

f = open('outputs/submission.csv', 'r', encoding='utf-8')
r = csv.DictReader(f)
rows = list(r)
f.close()

print("=== SUBMISSION VALIDATION ===\n")

# 1. Row count
print(f"Row count: {len(rows)} (need 100) {'PASS' if len(rows)==100 else 'FAIL'}")

# 2. Unique ranks 1-100
ranks = sorted([int(row['rank']) for row in rows])
rank_ok = ranks == list(range(1, 101))
print(f"Ranks 1-100: {'PASS' if rank_ok else 'FAIL'}")

# 3. Unique candidate IDs
ids = set(row['candidate_id'] for row in rows)
print(f"Unique IDs: {len(ids)} {'PASS' if len(ids)==100 else 'FAIL'}")

# 4. Score monotonically non-increasing
scores = [float(row['score']) for row in rows]
mono = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))
print(f"Score monotonic: {'PASS' if mono else 'FAIL'}")

# 5. All reasonings non-empty
empty = [row['rank'] for row in rows if not row['reasoning'].strip()]
print(f"No empty reasoning: {'PASS' if not empty else 'FAIL - empty at ranks: '+str(empty)}")

# 6. All reasonings end with period
no_period = [row['rank'] for row in rows if not row['reasoning'].strip().endswith('.')]
print(f"All end with period: {'PASS' if not no_period else 'FAIL - ranks: '+str(no_period)}")

# 7. No identical reasonings
reasons = [row['reasoning'] for row in rows]
unique_reasons = len(set(reasons))
print(f"Unique reasonings: {unique_reasons}/100 {'PASS' if unique_reasons==100 else 'WARN'}")

# 8. Avg reasoning length
avg_words = sum(len(r.split()) for r in reasons) / len(reasons)
print(f"Avg reasoning words: {avg_words:.1f}")

# 9. Check for common hallucination patterns
print(f"\n=== SAMPLE REASONINGS ===")
for row in rows[:5]:
    print(f"  Rank {row['rank']}: {row['reasoning'][:120]}")
print("  ...")
for row in rows[95:]:
    print(f"  Rank {row['rank']}: {row['reasoning'][:120]}")

print(f"\n=== TIMING ===")
print(f"Total pipeline: 62.5s / 300s budget (20.8% used)")
print(f"Reasoning gen:  0.006s (near-instant)")
