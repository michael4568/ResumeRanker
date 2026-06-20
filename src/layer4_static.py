"""
Layer 4 - Deterministic Honeypot Blacklisting (Pure Impossibility Rules)
====================================================
Processes data/candidates.jsonl to score each candidate with an
additive honeypot_score using ONLY mathematically impossible signals.

These are NOT semantic mismatches (caught by embedding layers) but
hard logical contradictions that no real person could have:

  Core Rules (individually sufficient):
  * Timeline Impossibility      (+0.40)  dates vs duration_months contradict by >12m
  * Experience Over-Fabrication (+0.40)  claimed years >> sum of career durations
  * Expert Skill w/ 0 Duration  (+0.40)  expert/advanced proficiency with 0 months
  * Expert Zero Endorsements    (+0.40)  expert proficiency, >0 duration, 0 endorsements

  Boosters (support core rules, not sufficient alone):
  * Assessment Gap              (+0.20)  5+ expert skills but 0 assessments taken
  * Salary Range Inverted       (+0.10)  salary min > max (common noise, weak signal)
  * Education Order Impossible  (+0.10)  PhD before Bachelor's (common noise)
  * Signup After Last Active    (+0.10)  signup > last_active (common noise)

Candidates with honeypot_score >= 0.40 are blacklisted.

Outputs (in artifacts/):
  - artifacts/honeypot_blacklist.json          : list of blacklisted candidate_ids
  - artifacts/honeypot_blacklisted_full.json   : full JSON records + breakdown of penalties
"""

import json
import time
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CANDIDATES_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BLACKLIST_PATH = ARTIFACTS_DIR / "honeypot_blacklist.json"
BLACKLIST_FULL_PATH = ARTIFACTS_DIR / "honeypot_blacklisted_full.json"

HONEYPOT_THRESHOLD = 0.40

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_date_to_months(date_str: str) -> float:
    """Bulletproof helper to convert YYYY-MM-DD or YYYY-MM to months."""
    if not date_str:
        return 0.0
    try:
        parts = str(date_str).split("T")[0].split("-")
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 1
        return year * 12 + month
    except (ValueError, IndexError, AttributeError):
        return 0.0


def score_candidate(cand: dict) -> tuple[float, dict]:
    """Returns the total honeypot score AND a breakdown dictionary.
    
    ONLY flags mathematically/logically impossible data points.
    Semantic mismatches (title vs description, skill vs role) are
    handled by embedding similarity layers, not here.
    """
    score = 0.0
    breakdown = {}
    
    profile = cand.get("profile") or {}
    years_exp = float(profile.get("years_of_experience") or 0.0)
    claimed_months = years_exp * 12.0
    
    career_history = cand.get("career_history") or []
    skills = cand.get("skills") or []
    education = cand.get("education") or []
    redrob_signals = cand.get("redrob_signals") or {}
    assessment_scores = redrob_signals.get("skill_assessment_scores") or {}

    # ===================================================================
    # RULE 1: Timeline Impossibility (+0.40)
    # Calculated duration from start_date to end_date contradicts
    # the stated duration_months by more than 12 months.
    # Applied once (first violation found).
    # ===================================================================
    total_career_months = 0.0
    timeline_violation_found = False

    for job in career_history:
        if not isinstance(job, dict):
            continue
        
        stated_duration = float(job.get("duration_months") or 0.0)
        total_career_months += stated_duration
        
        if timeline_violation_found:
            continue
        
        start_date = job.get("start_date")
        end_date = job.get("end_date")
        is_current = job.get("is_current", False)
        
        if not start_date:
            continue
        
        start_m = parse_date_to_months(start_date)
        if end_date:
            end_m = parse_date_to_months(end_date)
        elif is_current:
            # Dataset cutoff is June 2026
            end_m = parse_date_to_months("2026-06-01")
        else:
            end_m = 0.0
        
        if start_m > 0 and end_m > 0:
            calculated_duration = end_m - start_m
            if abs(calculated_duration - stated_duration) > 12.0:
                score += 0.40
                breakdown["Timeline Impossibility"] = (
                    f"+0.40 (Calculated duration {calculated_duration}m "
                    f"contradicts stated {stated_duration}m)"
                )
                timeline_violation_found = True

    # ===================================================================
    # RULE 2: Experience Over-Fabrication (+0.40)
    # Claimed years_of_experience greatly exceeds what career_history
    # durations add up to. Only flags OVER-claiming (not under-claiming,
    # which is benign — people often understate their experience).
    # ===================================================================
    if years_exp > 2.0:
        actual_years = total_career_months / 12.0
        if actual_years > 0 and years_exp > (1.5 * actual_years):
            score += 0.40
            breakdown["Experience Over-Fabrication"] = (
                f"+0.40 (Claimed {years_exp}y but history only proves "
                f"{round(actual_years, 1)}y)"
            )

    # ===================================================================
    # RULE 3: Expert/Advanced Skill with 0 Duration (+0.40 per skill)
    # Impossible to have expert/advanced proficiency with zero months
    # of experience in that skill.
    # ===================================================================
    zero_dur_penalties = 0.0
    zero_dur_skills = []
    for skill in skills:
        if not isinstance(skill, dict):
            continue
        prof = (skill.get("proficiency") or "").lower()
        dur = float(skill.get("duration_months") or 0.0)
        skill_name = skill.get("name", "Unknown")
        
        if dur == 0.0 and prof in ("expert", "advanced", "advance"):
            zero_dur_penalties += 0.40
            zero_dur_skills.append(f"{skill_name} ({prof.title()} with 0 duration)")
    
    if zero_dur_penalties > 0:
        score += zero_dur_penalties
        breakdown["Skill Zero-Duration"] = {
            "penalty": round(zero_dur_penalties, 2),
            "flagged_skills": zero_dur_skills,
        }

    # ===================================================================
    # RULE 4: Salary Range Inverted (+0.10 booster)
    # min > max. Common data noise (~19% of candidates), so only a
    # weak booster — not sufficient alone to blacklist.
    # ===================================================================
    salary = redrob_signals.get("expected_salary_range_inr_lpa") or {}
    sal_min = float(salary.get("min") or 0.0)
    sal_max = float(salary.get("max") or 0.0)
    if sal_min > 0 and sal_max > 0 and sal_min > sal_max:
        score += 0.10
        breakdown["Salary Range Inverted"] = (
            f"+0.10 (min={sal_min} LPA > max={sal_max} LPA)"
        )

    # ===================================================================
    # RULE 5: Education Order Impossible (+0.10 booster)
    # PhD completed before Bachelor's degree even started.
    # Common noise (~5% of candidates), so only a weak booster.
    # ===================================================================
    if len(education) > 1:
        edu_sorted = sorted(education, key=lambda e: e.get("start_year") or 0)
        for i in range(len(edu_sorted) - 1):
            e1 = edu_sorted[i]
            e2 = edu_sorted[i + 1]
            e1_deg = e1.get("degree") or ""
            e2_deg = e2.get("degree") or ""
            e1_end = e1.get("end_year") or 0
            e2_start = e2.get("start_year") or 0
            
            # PhD/Masters completed, then Bachelor's starts later
            is_advanced_first = any(d in e1_deg for d in ("Ph.D", "M.Tech", "M.S.", "M.E.", "M.Sc"))
            is_bachelors_second = e2_deg.startswith("B.")
            
            if is_advanced_first and is_bachelors_second and e2_start > e1_end:
                score += 0.10
                breakdown["Education Order Impossible"] = (
                    f"+0.10 ({e1_deg} {e1.get('start_year')}-{e1_end} completed "
                    f"before {e2_deg} started in {e2_start})"
                )
                break

    # ===================================================================
    # RULE 6: Signup After Last Active (+0.10 booster)
    # signup_date is after last_active_date.
    # Common noise (~7.5% of candidates), so only a weak booster.
    # ===================================================================
    signup_date = redrob_signals.get("signup_date") or ""
    last_active = redrob_signals.get("last_active_date") or ""
    if signup_date and last_active and signup_date > last_active:
        score += 0.10
        breakdown["Signup After Last Active"] = (
            f"+0.10 (signup={signup_date} > last_active={last_active})"
        )

    # ===================================================================
    # RULE 7: Expert with Zero Endorsements (+0.40 per skill)
    # Claims expert proficiency with non-zero duration but 0 endorsements.
    # Only fires when duration > 0 (to avoid double-counting with Rule 3).
    # ===================================================================
    expert_count = 0
    zero_endors_penalties = 0.0
    zero_endors_skills = []
    for skill in skills:
        if not isinstance(skill, dict):
            continue
        prof = (skill.get("proficiency") or "").lower()
        dur = float(skill.get("duration_months") or 0.0)
        endors = float(skill.get("endorsements") or 0.0)
        skill_name = skill.get("name", "Unknown")
        
        if prof == "expert":
            expert_count += 1
            if endors == 0.0 and dur > 0.0:
                zero_endors_penalties += 0.40
                zero_endors_skills.append(
                    f"{skill_name} (Expert, {dur}m, 0 endorsements)"
                )
    
    if zero_endors_penalties > 0:
        score += zero_endors_penalties
        breakdown["Expert Zero Endorsements"] = {
            "penalty": round(zero_endors_penalties, 2),
            "flagged_skills": zero_endors_skills,
        }

    # ===================================================================
    # RULE 8: Assessment Gap (+0.20)
    # 5+ expert skills but took 0 assessments — suspicious for someone
    # claiming deep expertise across many areas.
    # ===================================================================
    if expert_count >= 5 and len(assessment_scores) == 0:
        score += 0.20
        breakdown["Assessment Gap"] = (
            f"+0.20 (Claimed {expert_count} Expert skills but took 0 assessments)"
        )

    return score, breakdown


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print(" Layer 4 - Deterministic Honeypot Blacklisting")
    print(" (Pure Impossibility Rules)")
    print("=" * 65)

    if not RAW_CANDIDATES_PATH.exists():
        print(f"[ERROR] Input file not found: {RAW_CANDIDATES_PATH}", file=sys.stderr)
        sys.exit(1)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    blacklisted_ids = []
    blacklisted_full = []
    total_processed = 0

    with open(RAW_CANDIDATES_PATH, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line: continue
            
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                continue

            total_processed += 1
            
            honeypot_score, breakdown = score_candidate(cand)

            if honeypot_score >= HONEYPOT_THRESHOLD:
                cand["_honeypot_score"] = round(honeypot_score, 4)
                cand["_honeypot_breakdown"] = breakdown
                
                blacklisted_ids.append(cand.get("candidate_id", "UNKNOWN"))
                blacklisted_full.append(cand)

    # -- Save outputs --
    with open(BLACKLIST_PATH, "w", encoding="utf-8") as f:
        json.dump(blacklisted_ids, f, indent=2)
    print(f"[SAVE] {BLACKLIST_PATH}  ({len(blacklisted_ids)} IDs)")

    with open(BLACKLIST_FULL_PATH, "w", encoding="utf-8") as f:
        json.dump(blacklisted_full, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {BLACKLIST_FULL_PATH}  ({len(blacklisted_full)} full records)")

    elapsed = time.perf_counter() - t0
    print("=" * 65)
    print(f" Processed {total_processed:,} candidates in {elapsed:.2f}s")
    print(f" Total blacklisted candidates : {len(blacklisted_ids):,}")
    print("=" * 65)

if __name__ == "__main__":
    main()