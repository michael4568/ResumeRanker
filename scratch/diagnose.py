"""Diagnose which rules fire too broadly."""
import json
from collections import Counter

with open("artifacts/honeypot_blacklisted_full.json", "r", encoding="utf-8") as f:
    blacklisted = json.load(f)

print(f"Total blacklisted: {len(blacklisted)}")

# Count each rule
rule_counts = Counter()
for c in blacklisted:
    for rule in c.get("_honeypot_breakdown", {}):
        rule_counts[rule] += 1

print("\nRULE FREQUENCY:")
for rule, count in rule_counts.most_common():
    print(f"  {rule}: {count}")

# Count combos
combo_counts = Counter()
for c in blacklisted:
    combo = tuple(sorted(c.get("_honeypot_breakdown", {}).keys()))
    combo_counts[combo] += 1

print("\nTOP COMBOS:")
for combo, count in combo_counts.most_common(15):
    print(f"  {count:6d}  {combo}")

# Score distribution
score_buckets = Counter()
for c in blacklisted:
    s = c.get("_honeypot_score", 0)
    bucket = round(s * 2) / 2  # round to nearest 0.5
    score_buckets[bucket] += 1

print("\nSCORE DISTRIBUTION:")
for bucket in sorted(score_buckets.keys()):
    print(f"  {bucket:.1f}: {score_buckets[bucket]:6d}")

# Candidates caught ONLY by salary inversion
only_salary = sum(1 for c in blacklisted 
                  if list(c.get("_honeypot_breakdown", {}).keys()) == ["Salary Range Inverted"])
print(f"\nCaught ONLY by salary inversion: {only_salary}")

only_timeline = sum(1 for c in blacklisted
                    if list(c.get("_honeypot_breakdown", {}).keys()) == ["Timeline Impossibility"])
print(f"Caught ONLY by timeline: {only_timeline}")

only_exp = sum(1 for c in blacklisted
               if list(c.get("_honeypot_breakdown", {}).keys()) == ["Experience Over-Fabrication"])
print(f"Caught ONLY by exp fabrication: {only_exp}")

only_zero_dur = sum(1 for c in blacklisted
                    if list(c.get("_honeypot_breakdown", {}).keys()) == ["Skill Zero-Duration"])
print(f"Caught ONLY by zero-dur skills: {only_zero_dur}")

only_endors = sum(1 for c in blacklisted
                  if list(c.get("_honeypot_breakdown", {}).keys()) == ["Expert Zero Endorsements"])
print(f"Caught ONLY by expert 0 endorsements: {only_endors}")
