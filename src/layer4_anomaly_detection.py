"""
Layer 4 – Anomaly Detection & Honeypot Blacklisting
====================================================
Processes data/candidates.jsonl in TWO phases:

  Phase 1 – Train an IsolationForest on a global skill matrix (sample up to
             MAX_TRAIN_ROWS rows via reservoir sampling) to identify the top
             1% most statistically absurd skill claims.

  Phase 2 – Score each candidate with an additive honeypot_score using:
               • Temporal DAG Violation     (+0.30)
               • Experience Fabrication     (+0.30)
               • Assessment Ghosting        (+0.15)
               • ML Extreme Skill Outliers  (+0.10 per flag, capped at +0.30)

  Candidates with honeypot_score >= 0.40 are blacklisted.

Outputs (in artifacts/):
  - artifacts/honeypot_blacklist.json          : list of blacklisted candidate_ids
  - artifacts/honeypot_blacklisted_full.json   : full JSON records of blacklisted candidates
"""

import json
import time
import sys
from pathlib import Path

import random
import numpy as np
from sklearn.ensemble import IsolationForest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CANDIDATES_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
BLACKLIST_PATH = ARTIFACTS_DIR / "honeypot_blacklist.json"
BLACKLIST_FULL_PATH = ARTIFACTS_DIR / "honeypot_blacklisted_full.json"

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
HONEYPOT_THRESHOLD = 0.40
ISOLATION_FOREST_CONTAMINATION = 0.01
ISOLATION_FOREST_RANDOM_STATE = 42
MAX_TRAIN_ROWS = 200_000        # reservoir sample cap for IsolationForest training
PROGRESS_INTERVAL = 10_000     # print a progress line every N candidates

PROFICIENCY_MAP = {
    "beginner": 1,
    "intermediate": 2,
    "advanced": 3,
}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_skill_row(skill: dict, assessment_scores: dict) -> list:
    """
    Convert a single skill dict into a numeric feature row:
    [proficiency_int, duration_months, endorsements, assessment_score]
    """
    prof_str = skill.get("proficiency", "beginner")
    prof_int = PROFICIENCY_MAP.get(prof_str, 1)
    duration = float(skill.get("duration_months") or 0.0)
    endorsements = float(skill.get("endorsements") or 0.0)
    skill_name = skill.get("name", "")
    assessment_score = float(assessment_scores.get(skill_name, -1.0))
    return [prof_int, duration, endorsements, assessment_score]


def _compute_career_months(career_history: list) -> float:
    """Sum duration_months across all jobs in career_history."""
    total = 0.0
    for job in career_history:
        if not isinstance(job, dict):
            continue
        total += float(job.get("duration_months") or 0.0)
    return total


# ---------------------------------------------------------------------------
# Phase 1 – Build IsolationForest on the global skill matrix
# ---------------------------------------------------------------------------

def train_isolation_forest(jsonl_path: Path) -> IsolationForest:
    """
    Fast streaming pass: collect skill rows via reservoir sampling (capped at
    MAX_TRAIN_ROWS) then fit an IsolationForest.
    Reservoir sampling keeps memory bounded regardless of file size.
    Returns the trained model.
    """
    print(f"[Phase 1] Streaming candidates to build skill matrix (reservoir cap={MAX_TRAIN_ROWS:,}) …")
    t0 = time.perf_counter()

    reservoir: list[list] = []  # fixed-size reservoir
    seen_rows = 0
    cand_count = 0

    rng = random.Random(ISOLATION_FOREST_RANDOM_STATE)

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                continue

            cand_count += 1
            if cand_count % PROGRESS_INTERVAL == 0:
                print(f"  [Phase 1] {cand_count:,} candidates scanned, "
                      f"{len(reservoir):,} rows in reservoir … "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)

            assessment_scores: dict = (
                cand.get("redrob_signals") or {}
            ).get("skill_assessment_scores") or {}

            skills = cand.get("skills") or []
            for skill in skills:
                if not isinstance(skill, dict):
                    continue
                row = _get_skill_row(skill, assessment_scores)
                seen_rows += 1
                if len(reservoir) < MAX_TRAIN_ROWS:
                    reservoir.append(row)
                else:
                    # Reservoir sampling: replace a random slot
                    j = rng.randint(0, seen_rows - 1)
                    if j < MAX_TRAIN_ROWS:
                        reservoir[j] = row

    if not reservoir:
        print("[WARN] No skill rows found – skipping IsolationForest.")
        return None

    X = np.array(reservoir, dtype=np.float32)
    print(f"[Phase 1] Skill matrix: {X.shape}  |  total rows seen: {seen_rows:,}  "
          f"|  elapsed: {time.perf_counter() - t0:.1f}s")
    print("[Phase 1] Training IsolationForest (contamination=0.01) …", flush=True)

    iso = IsolationForest(
        contamination=ISOLATION_FOREST_CONTAMINATION,
        random_state=ISOLATION_FOREST_RANDOM_STATE,
        n_estimators=100,
        n_jobs=-1,
    )
    iso.fit(X)

    elapsed = time.perf_counter() - t0
    print(f"[Phase 1] Training complete in {elapsed:.2f}s")
    return iso


# ---------------------------------------------------------------------------
# Phase 2 – Score every candidate and produce the blacklist
# ---------------------------------------------------------------------------

def score_candidates(jsonl_path: Path, iso_model) -> tuple[list[str], list[dict]]:
    """
    Stream candidates again, apply all four penalty rules,
    and collect blacklisted IDs + their full records.
    Returns (blacklisted_ids, blacklisted_full_records).
    """
    print("[Phase 2] Scoring candidates …", flush=True)
    t0 = time.perf_counter()

    blacklisted_ids: list[str] = []
    blacklisted_full: list[dict] = []

    total_processed = 0

    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                cand = json.loads(line)
            except json.JSONDecodeError:
                continue

            total_processed += 1
            if total_processed % PROGRESS_INTERVAL == 0:
                print(f"  [Phase 2] {total_processed:,} scored, "
                      f"{len(blacklisted_ids):,} blacklisted so far … "
                      f"({time.perf_counter() - t0:.0f}s)", flush=True)
            honeypot_score = 0.0

            # ── Extract fields safely ─────────────────────────────────────
            candidate_id: str = cand.get("candidate_id", "UNKNOWN")
            profile: dict = cand.get("profile") or {}
            years_of_experience: float = float(profile.get("years_of_experience") or 0.0)
            career_history: list = cand.get("career_history") or []
            skills: list = cand.get("skills") or []
            redrob_signals: dict = cand.get("redrob_signals") or {}
            assessment_scores: dict = redrob_signals.get("skill_assessment_scores") or {}

            # ── Derived values ────────────────────────────────────────────
            total_career_months: float = _compute_career_months(career_history)
            claimed_months: float = years_of_experience * 12.0

            # ─────────────────────────────────────────────────────────────
            # Rule 1 – Temporal DAG Violation (+0.30)
            # total_career_months > (claimed_months + 24)
            # ─────────────────────────────────────────────────────────────
            if total_career_months > (claimed_months + 24.0):
                honeypot_score += 0.30

            # ─────────────────────────────────────────────────────────────
            # Rule 2 – Experience Fabrication (+0.30)
            # years_of_experience > 3.0  AND
            # years_of_experience > 2 * (total_career_months / 12)
            # ─────────────────────────────────────────────────────────────
            if years_of_experience > 3.0:
                if total_career_months > 0:
                    actual_years = total_career_months / 12.0
                    if years_of_experience > 2.0 * actual_years:
                        honeypot_score += 0.30
                else:
                    # Zero career history but positive claimed experience → fabrication
                    honeypot_score += 0.30

            # ─────────────────────────────────────────────────────────────
            # Rule 3 – Assessment Ghosting (+0.15)
            # advanced_count >= 10 AND assessment_scores dict is empty
            # ─────────────────────────────────────────────────────────────
            advanced_count = sum(
                1 for s in skills
                if isinstance(s, dict) and s.get("proficiency") == "advanced"
            )
            if advanced_count >= 10 and not assessment_scores:
                honeypot_score += 0.15

            # ─────────────────────────────────────────────────────────────
            # Rule 4 – ML Extreme Skill Outliers (+0.10 per flag, cap +0.30)
            # Batch all eligible skills into ONE predict() call for speed.
            # ─────────────────────────────────────────────────────────────
            if iso_model is not None and skills:
                eligible_rows = []
                for skill in skills:
                    if not isinstance(skill, dict):
                        continue
                    prof_str = skill.get("proficiency", "beginner")
                    prof_int = PROFICIENCY_MAP.get(prof_str, 1)
                    if prof_int >= 2:  # intermediate or advanced only
                        eligible_rows.append(_get_skill_row(skill, assessment_scores))

                if eligible_rows:
                    X_batch = np.array(eligible_rows, dtype=np.float32)
                    predictions = iso_model.predict(X_batch)  # single batched call
                    anomaly_count = int(np.sum(predictions == -1))
                    skill_penalty = min(anomaly_count * 0.10, 0.30)  # <--- The fix
                    honeypot_score += skill_penalty

            # ─────────────────────────────────────────────────────────────
            # Blacklist if threshold crossed
            # ─────────────────────────────────────────────────────────────
            if honeypot_score >= HONEYPOT_THRESHOLD:
                blacklisted_ids.append(candidate_id)
                # Attach computed score for transparency in the full dump
                cand["_honeypot_score"] = round(honeypot_score, 4)
                blacklisted_full.append(cand)

    elapsed = time.perf_counter() - t0
    print(f"[Phase 2] Processed {total_processed:,} candidates in {elapsed:.2f}s")
    return blacklisted_ids, blacklisted_full


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print(" Layer 4 – Honeypot Anomaly Detection & Blacklisting")
    print(f" Input  : {RAW_CANDIDATES_PATH}")
    print(f" Threshold : honeypot_score >= {HONEYPOT_THRESHOLD}")
    print("=" * 65)

    if not RAW_CANDIDATES_PATH.exists():
        print(f"[ERROR] Input file not found: {RAW_CANDIDATES_PATH}", file=sys.stderr)
        sys.exit(1)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    global_start = time.perf_counter()

    # ── Phase 1: Train IsolationForest ──────────────────────────────────
    iso_model = train_isolation_forest(RAW_CANDIDATES_PATH)

    # ── Phase 2: Score & collect blacklist ──────────────────────────────
    blacklisted_ids, blacklisted_full = score_candidates(RAW_CANDIDATES_PATH, iso_model)

    # ── Save outputs ─────────────────────────────────────────────────────
    with open(BLACKLIST_PATH, "w", encoding="utf-8") as f:
        json.dump(blacklisted_ids, f, indent=2)
    print(f"[SAVE] {BLACKLIST_PATH}  ({len(blacklisted_ids)} IDs)")

    with open(BLACKLIST_FULL_PATH, "w", encoding="utf-8") as f:
        json.dump(blacklisted_full, f, indent=2, ensure_ascii=False)
    print(f"[SAVE] {BLACKLIST_FULL_PATH}  ({len(blacklisted_full)} full records)")

    total_elapsed = time.perf_counter() - global_start
    print("=" * 65)
    print(f" [DONE] Total elapsed     : {total_elapsed:.2f}s")
    print(f" [DONE] Blacklisted count : {len(blacklisted_ids):,}")
    print("=" * 65)


if __name__ == "__main__":
    main()
