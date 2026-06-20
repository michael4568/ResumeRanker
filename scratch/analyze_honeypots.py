"""
Deep analysis of sample_candidates.json to discover ALL honeypot patterns.
Scans every field for anomalies and impossible combinations.
"""
import json
from pathlib import Path
from collections import Counter, defaultdict

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_candidates.json"

with open(DATA_PATH, "r", encoding="utf-8") as f:
    candidates = json.load(f)

print(f"Total candidates in sample: {len(candidates)}")
print("=" * 80)

# ── Collect stats for every candidate ──────────────────────────────────────────

anomalies = defaultdict(list)  # anomaly_type -> list of (cand_id, detail)

for cand in candidates:
    cid = cand.get("candidate_id", "?")
    profile = cand.get("profile", {})
    career = cand.get("career_history", [])
    skills = cand.get("skills", [])
    education = cand.get("education", [])
    certs = cand.get("certifications", [])
    redrob = cand.get("redrob_signals", {})
    
    years_exp = float(profile.get("years_of_experience", 0))
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    current_title = profile.get("current_title", "")
    current_company = profile.get("current_company", "")
    
    # ── 1. Title / Description Mismatch ──────────────────────────────
    # Job title doesn't match the job description at all
    for job in career:
        title = (job.get("title") or "").lower()
        desc = (job.get("description") or "").lower()
        
        # Check for extreme mismatches
        title_domain = set()
        desc_domain = set()
        
        tech_kw = {"software", "engineer", "developer", "backend", "frontend", "devops", "data", "ml", "machine learning", "qa", "test"}
        nontech_kw = {"marketing", "sales", "hr", "accounting", "accountant", "content", "support", "customer", "operations", "mechanical", "civil"}
        
        for kw in tech_kw:
            if kw in title: title_domain.add("tech")
            if kw in desc: desc_domain.add("tech")
        for kw in nontech_kw:
            if kw in title: title_domain.add("nontech")
            if kw in desc: desc_domain.add("nontech")
    
    # ── 2. Headline Years vs Profile Years Mismatch ──────────────────
    import re
    headline_years_match = re.search(r'(\d+\.?\d*)\+?\s*yr', headline)
    if headline_years_match:
        headline_years = float(headline_years_match.group(1))
        if abs(headline_years - years_exp) > 2.0:
            anomalies["headline_vs_profile_years"].append(
                (cid, f"headline={headline_years}, profile={years_exp}")
            )
    
    # ── 3. Summary says "marketing manager" but title is different ───
    if "marketing manager" in summary.lower() and "marketing" not in current_title.lower():
        anomalies["summary_template_mismatch"].append(
            (cid, f"Summary says 'marketing manager' but title is '{current_title}'")
        )
    
    # ── 4. Temporal DAG: total career months > claimed experience ────
    total_career_months = sum(float(j.get("duration_months", 0)) for j in career if isinstance(j, dict))
    claimed_months = years_exp * 12
    if total_career_months > claimed_months + 12:
        anomalies["temporal_dag_violation"].append(
            (cid, f"career={total_career_months}m, claimed={claimed_months}m")
        )
    
    # ── 5. Experience Fabrication: claimed >> actual ──────────────────
    if years_exp > 2.0:
        actual_years = total_career_months / 12.0
        if years_exp > 1.3 * actual_years:
            anomalies["experience_fabrication"].append(
                (cid, f"claimed={years_exp}y, actual={round(actual_years,1)}y")
            )
    
    # ── 6. Timeline Impossibility ────────────────────────────────────
    for job in career:
        start = job.get("start_date")
        end = job.get("end_date")
        dur = float(job.get("duration_months", 0))
        is_current = job.get("is_current", False)
        
        if start:
            parts = start.split("T")[0].split("-")
            start_m = int(parts[0]) * 12 + int(parts[1])
            
            if end:
                parts2 = end.split("T")[0].split("-")
                end_m = int(parts2[0]) * 12 + int(parts2[1])
            elif is_current:
                end_m = 2026 * 12 + 6
            else:
                end_m = 0
            
            if start_m > 0 and end_m > 0:
                calc_dur = end_m - start_m
                if abs(calc_dur - dur) > 12:
                    anomalies["timeline_impossibility"].append(
                        (cid, f"job='{job.get('title')}', calc={calc_dur}m, stated={dur}m")
                    )
                    break  # once per candidate
    
    # ── 7. Skill Inflation: Expert with 0 endorsements/0 duration ────
    for skill in skills:
        prof = (skill.get("proficiency") or "").lower()
        dur = float(skill.get("duration_months", 0))
        endors = float(skill.get("endorsements", 0))
        name = skill.get("name", "?")
        
        if prof == "expert" and endors == 0 and dur != 0:
            anomalies["expert_zero_endorsements"].append((cid, name))
        if prof in ("expert", "advanced", "advance") and dur == 0:
            anomalies["expert_advanced_zero_duration"].append((cid, f"{name} ({prof})"))
    
    # ── 8. Skill duration > total career duration ────────────────────
    for skill in skills:
        dur = float(skill.get("duration_months", 0))
        if dur > total_career_months + 12 and total_career_months > 0:
            anomalies["skill_duration_exceeds_career"].append(
                (cid, f"{skill.get('name')}: {dur}m skill vs {total_career_months}m career")
            )
    
    # ── 9. Salary range inverted (min > max) ─────────────────────────
    salary = redrob.get("expected_salary_range_inr_lpa", {})
    if salary:
        sal_min = float(salary.get("min", 0))
        sal_max = float(salary.get("max", 0))
        if sal_min > sal_max and sal_max > 0:
            anomalies["salary_inverted"].append(
                (cid, f"min={sal_min}, max={sal_max}")
            )
    
    # ── 10. signup_date > last_active_date (time-travel) ──────────────
    signup = redrob.get("signup_date", "")
    last_active = redrob.get("last_active_date", "")
    if signup and last_active and signup > last_active:
        anomalies["signup_after_last_active"].append(
            (cid, f"signup={signup}, last_active={last_active}")
        )
    
    # ── 11. Assessment Gap: many expert skills, zero assessments ──────
    expert_count = sum(1 for s in skills if (s.get("proficiency") or "").lower() == "expert")
    assessment_scores = redrob.get("skill_assessment_scores", {})
    if expert_count >= 5 and len(assessment_scores) == 0:
        anomalies["assessment_gap"].append(
            (cid, f"{expert_count} expert skills, 0 assessments")
        )
    
    # ── 12. Job title wildly mismatches company industry ──────────────
    # e.g., "Mechanical Engineer" at a "Software" company
    for job in career:
        title = (job.get("title") or "").lower()
        industry = (job.get("industry") or "").lower()
        
        mech_titles = {"mechanical engineer", "civil engineer"}
        sw_industries = {"software", "saas", "fintech", "gaming", "e-commerce"}
        
        if title in mech_titles and industry in sw_industries:
            anomalies["title_industry_mismatch"].append(
                (cid, f"'{job.get('title')}' at '{job.get('industry')}' company '{job.get('company')}'")
            )
    
    # ── 13. Education anomalies ──────────────────────────────────────
    for edu in education:
        start_y = edu.get("start_year", 0)
        end_y = edu.get("end_year", 0)
        degree = edu.get("degree", "")
        field = edu.get("field_of_study", "")
        
        # PhD taking less than 2 years or more than 8
        if "Ph.D" in degree:
            dur_y = end_y - start_y
            if dur_y < 2 or dur_y > 8:
                anomalies["phd_duration_anomaly"].append(
                    (cid, f"PhD {start_y}-{end_y} ({dur_y}y)")
                )
        
        # B.Tech/B.E. < 3 years or > 5 years
        if degree in ("B.Tech", "B.E.", "B.Sc"):
            dur_y = end_y - start_y
            if dur_y < 2 or dur_y > 6:
                anomalies["bachelors_duration_anomaly"].append(
                    (cid, f"{degree} {start_y}-{end_y} ({dur_y}y)")
                )
        
        # Education end year overlaps with earlier education start
        if len(education) > 1:
            # Check if degrees overlap in impossible ways
            pass  # handled below
    
    # Education timeline overlap check
    if len(education) > 1:
        edu_sorted = sorted(education, key=lambda e: e.get("start_year", 0))
        for i in range(len(edu_sorted) - 1):
            e1_end = edu_sorted[i].get("end_year", 0)
            e2_start = edu_sorted[i+1].get("start_year", 0)
            # Later degree starting before earlier one ends
            # (some overlap ok for concurrent, but PhD before bachelors is wrong)
            e1_deg = edu_sorted[i].get("degree", "")
            e2_deg = edu_sorted[i+1].get("degree", "")
            if "Ph.D" in e1_deg and "B." in e2_deg and e2_start > e1_end:
                anomalies["edu_order_impossible"].append(
                    (cid, f"PhD ({edu_sorted[i].get('start_year')}-{edu_sorted[i].get('end_year')}) before Bachelor's ({edu_sorted[i+1].get('start_year')}-{edu_sorted[i+1].get('end_year')})")
                )
    
    # ── 14. Career before education ended ─────────────────────────────
    earliest_edu_end = min((e.get("end_year", 9999) for e in education), default=9999)
    if career:
        earliest_career_start = None
        for job in career:
            sd = job.get("start_date")
            if sd:
                sy = int(sd.split("-")[0])
                if earliest_career_start is None or sy < earliest_career_start:
                    earliest_career_start = sy
        
        # Career started WAY before education ended
        if earliest_career_start and earliest_edu_end < 9999:
            pass  # Some people work during education, not necessarily anomalous
    
    # ── 15. Description-title cross-domain check ─────────────────────
    for job in career:
        title = (job.get("title") or "").lower()
        desc = (job.get("description") or "").lower()
        
        # Title says one thing, description says completely different thing
        title_is_tech = any(kw in title for kw in ["engineer", "developer", "devops", "data scientist", "ml", "qa"])
        desc_is_accounting = any(kw in desc for kw in ["accounting", "month-end close", "financial reporting", "tax filing", "GAAP"])
        desc_is_marketing = any(kw in desc for kw in ["demand-generation", "content marketing", "paid acquisition", "seo", "email nurture"])
        desc_is_mechanical = any(kw in desc for kw in ["cad", "solidworks", "dfm", "prototype", "production tooling"])
        desc_is_support = any(kw in desc for kw in ["support agents", "tier-1", "tier-2", "escalation process", "knowledge base"])
        desc_is_sales = any(kw in desc for kw in ["$1.8m arr", "sales cycle", "prospecting", "discovery", "commercial negotiation"])
        desc_is_warehouse = any(kw in desc for kw in ["fulfillment operations", "warehouses", "picking, packing", "cost per order"])
        
        # Title says marketing/HR but description talks about engineering
        title_is_nontech = any(kw in title for kw in ["marketing", "hr", "accountant", "sales", "content writer", "operations", "customer support", "project manager", "business analyst", "mechanical engineer", "civil engineer"])
        desc_is_tech = any(kw in desc for kw in ["react", "typescript", "python", "api", "kubernetes", "docker", "microservices", "terraform", "ci/cd", "spring boot", "kafka"])
        
        if title_is_tech and (desc_is_accounting or desc_is_marketing or desc_is_support or desc_is_sales or desc_is_warehouse):
            anomalies["title_desc_domain_mismatch"].append(
                (cid, f"Tech title '{job.get('title')}' but non-tech description")
            )
            break
        elif title_is_nontech and desc_is_tech:
            anomalies["title_desc_domain_mismatch"].append(
                (cid, f"Non-tech title '{job.get('title')}' but tech description")
            )
            break
    
    # ── 16. Overlapping career dates ─────────────────────────────────
    def to_months(ds):
        if not ds: return None
        parts = ds.split("T")[0].split("-")
        return int(parts[0]) * 12 + int(parts[1])
    
    job_intervals = []
    for job in career:
        s = to_months(job.get("start_date"))
        e = to_months(job.get("end_date"))
        if not e and job.get("is_current"):
            e = 2026 * 12 + 6
        if s and e:
            job_intervals.append((s, e, job.get("title")))
    
    job_intervals.sort()
    for i in range(len(job_intervals) - 1):
        _, e1, t1 = job_intervals[i]
        s2, _, t2 = job_intervals[i + 1]
        overlap = e1 - s2
        if overlap > 6:  # more than 6 months overlap
            anomalies["career_overlap"].append(
                (cid, f"'{t1}' and '{t2}' overlap by {overlap} months")
            )
            break
    
    # ── 17. Notice period impossibly long ─────────────────────────────
    notice = redrob.get("notice_period_days", 0)
    if notice and notice >= 150:
        anomalies["extreme_notice_period"].append(
            (cid, f"{notice} days")
        )
    
    # ── 18. Skill count outliers ──────────────────────────────────────
    if len(skills) >= 15:
        anomalies["excessive_skills"].append(
            (cid, f"{len(skills)} skills")
        )
    
    # ── 19. Career before education ─────────────────────────────────
    # Check if someone started working long before they finished any education
    latest_edu_end = max((e.get("end_year", 0) for e in education), default=0)
    
    # ── 20. Current job duration inconsistent with start_date ────────
    for job in career:
        if job.get("is_current"):
            sd = job.get("start_date")
            dur = float(job.get("duration_months", 0))
            if sd:
                s_m = to_months(sd)
                now_m = 2026 * 12 + 6
                expected_dur = now_m - s_m
                if abs(expected_dur - dur) > 12:
                    anomalies["current_job_duration_mismatch"].append(
                        (cid, f"Started {sd}, stated {dur}m, expected ~{expected_dur}m")
                    )
                    break

    # ── 21. Assessment score very low for self-claimed proficiency ────
    for skill_name, score in assessment_scores.items():
        # Find the skill in skills list
        for skill in skills:
            if skill.get("name") == skill_name:
                prof = (skill.get("proficiency") or "").lower()
                if prof in ("expert", "advanced") and score < 50:
                    anomalies["low_assessment_for_high_proficiency"].append(
                        (cid, f"{skill_name}: claims {prof}, scored {score}")
                    )
                break

# ── Print Report ──────────────────────────────────────────────────────────────

print("\n" + "=" * 80)
print("ANOMALY REPORT - SORTED BY FREQUENCY")
print("=" * 80)

# Sort by how many candidates each anomaly affects
sorted_anomalies = sorted(anomalies.items(), key=lambda x: -len(x[1]))

for anomaly_type, entries in sorted_anomalies:
    # Get unique candidate IDs
    unique_cids = set(e[0] for e in entries)
    print(f"\n{'-' * 70}")
    print(f"  {anomaly_type}: {len(unique_cids)} candidates ({len(entries)} instances)")
    print(f"{'-' * 70}")
    for cid, detail in entries[:10]:  # Show first 10
        print(f"    {cid}: {detail}")
    if len(entries) > 10:
        print(f"    ... and {len(entries) - 10} more")

# ── Cross-reference: how many anomalies per candidate ─────────────────────────
print("\n\n" + "=" * 80)
print("CANDIDATES WITH MOST ANOMALIES")
print("=" * 80)

cand_anomaly_count = Counter()
cand_anomaly_types = defaultdict(set)

for anomaly_type, entries in anomalies.items():
    for cid, _ in entries:
        cand_anomaly_count[cid] += 1
        cand_anomaly_types[cid].add(anomaly_type)

for cid, count in cand_anomaly_count.most_common(30):
    print(f"  {cid}: {count} anomalies -> {sorted(cand_anomaly_types[cid])}")

# ── Distribution of anomaly counts ──────────────────────────────────────────
print("\n\n" + "=" * 80)
print("DISTRIBUTION OF ANOMALY COUNTS")
print("=" * 80)

count_dist = Counter(cand_anomaly_count.values())
for n_anomalies in sorted(count_dist.keys()):
    print(f"  {n_anomalies} anomalies: {count_dist[n_anomalies]} candidates")

zero_anomaly = len(candidates) - len(cand_anomaly_count)
print(f"  0 anomalies: {zero_anomaly} candidates")

# ── Summary stats about candidate types ─────────────────────────────────────
print("\n\n" + "=" * 80)
print("CANDIDATE TYPE BREAKDOWN (by summary template)")
print("=" * 80)

summary_templates = Counter()
for cand in candidates:
    summary = cand.get("profile", {}).get("summary", "")
    if "machine learning engineer" in summary.lower()[:50]:
        summary_templates["ML Engineer"] += 1
    elif "software engineer" in summary.lower()[:30]:
        summary_templates["SWE"] += 1
    elif "software / data professional" in summary.lower()[:40]:
        summary_templates["Data/SWE Hybrid"] += 1
    elif "marketing manager" in summary.lower():
        summary_templates["Marketing Manager (template)"] += 1
    else:
        summary_templates["Other"] += 1

for template, count in summary_templates.most_common():
    print(f"  {template}: {count}")
