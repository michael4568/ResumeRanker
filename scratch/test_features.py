import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import spacy

def parse_date_to_months(date_str: str) -> float:
    if not date_str:
        return 0.0
    try:
        parts = str(date_str).split("T")[0].split("-")
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 1
        return year * 12 + month
    except (ValueError, IndexError, AttributeError):
        return 0.0

def score_honeypot_heuristics(cand: dict, blacklist_ids: set) -> tuple[float, dict, float, float]:
    """Computes the honeypot score, breakdown, timeline impossibility score, and expert inflation score."""
    score = 0.0
    breakdown = {}
    
    profile = cand.get("profile") or {}
    years_exp = float(profile.get("years_of_experience") or 0.0)
    
    career_history = cand.get("career_history") or []
    skills = cand.get("skills") or []
    education = cand.get("education") or []
    redrob_signals = cand.get("redrob_signals") or {}
    assessment_scores = redrob_signals.get("skill_assessment_scores") or {}

    timeline_impossibility = 0.0
    expert_inflation = 0.0

    # Rule 1: Timeline Impossibility (+0.40)
    total_career_months = 0.0
    timeline_violation_found = False

    for job in career_history:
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
            end_m = parse_date_to_months("2026-06-01")
        else:
            end_m = 0.0
        
        if start_m > 0 and end_m > 0:
            calculated_duration = end_m - start_m
            if abs(calculated_duration - stated_duration) > 12.0:
                score += 0.40
                breakdown["Timeline Impossibility"] = f"+0.40 (calc {calculated_duration}m vs stated {stated_duration}m)"
                timeline_violation_found = True
                timeline_impossibility = 1.0

    # Rule 2: Experience Over-Fabrication (+0.40)
    if years_exp > 2.0:
        actual_years = total_career_months / 12.0
        if actual_years > 0 and years_exp > (1.5 * actual_years):
            score += 0.40
            breakdown["Experience Over-Fabrication"] = f"+0.40 (claimed {years_exp}y vs history {round(actual_years, 1)}y)"

    # Rule 3: Expert Skill w/ 0 Duration (+0.40 per skill)
    zero_dur_penalties = 0.0
    for skill in skills:
        prof = (skill.get("proficiency") or "").lower()
        dur = float(skill.get("duration_months") or 0.0)
        if dur == 0.0 and prof in ("expert", "advanced", "advance"):
            zero_dur_penalties += 0.40
            expert_inflation += 1.0
    
    if zero_dur_penalties > 0:
        score += zero_dur_penalties
        breakdown["Skill Zero-Duration"] = zero_dur_penalties

    # Rule 4: Salary Range Inverted (+0.10 booster)
    salary = redrob_signals.get("expected_salary_range_inr_lpa") or {}
    sal_min = float(salary.get("min") or 0.0)
    sal_max = float(salary.get("max") or 0.0)
    if sal_min > 0 and sal_max > 0 and sal_min > sal_max:
        score += 0.10
        breakdown["Salary Range Inverted"] = f"+0.10 (min={sal_min} > max={sal_max})"

    # Rule 5: Education Order Impossible (+0.10 booster)
    if len(education) > 1:
        edu_sorted = sorted(education, key=lambda e: e.get("start_year") or 0)
        for i in range(len(edu_sorted) - 1):
            e1 = edu_sorted[i]
            e2 = edu_sorted[i + 1]
            e1_deg = e1.get("degree") or ""
            e2_deg = e2.get("degree") or ""
            e1_end = e1.get("end_year") or 0
            e2_start = e2.get("start_year") or 0
            
            is_advanced_first = any(d in e1_deg for d in ("Ph.D", "M.Tech", "M.S.", "M.E.", "M.Sc"))
            is_bachelors_second = e2_deg.startswith("B.")
            if is_advanced_first and is_bachelors_second and e2_start > e1_end:
                score += 0.10
                breakdown["Education Order Impossible"] = f"+0.10"
                break

    # Rule 6: Signup After Last Active (+0.10 booster)
    signup_date = redrob_signals.get("signup_date") or ""
    last_active = redrob_signals.get("last_active_date") or ""
    if signup_date and last_active and signup_date > last_active:
        score += 0.10
        breakdown["Signup After Last Active"] = f"+0.10"

    # Rule 7: Expert with Zero Endorsements (+0.40 per skill)
    expert_count = 0
    zero_endors_penalties = 0.0
    for skill in skills:
        prof = (skill.get("proficiency") or "").lower()
        dur = float(skill.get("duration_months") or 0.0)
        endors = float(skill.get("endorsements") or 0.0)
        if prof == "expert":
            expert_count += 1
            if endors == 0.0 and dur > 0.0:
                zero_endors_penalties += 0.40
                expert_inflation += 1.0
    
    if zero_endors_penalties > 0:
        score += zero_endors_penalties
        breakdown["Expert Zero Endorsements"] = zero_endors_penalties

    # Rule 8: Assessment Gap (+0.20)
    if expert_count >= 5 and len(assessment_scores) == 0:
        score += 0.20
        breakdown["Assessment Gap"] = f"+0.20"

    return score, breakdown, timeline_impossibility, expert_inflation

def classify_skills(skills_list):
    must_have_categories = {
        "retrieval": ["embeddings-based retrieval systems", "sentence-transformers", "embeddings-based retrieval", "retrieval systems", "embeddings retrieval", "dense retrieval", "information retrieval", "retrieval", "embeddings"],
        "vector_db": ["vector databases", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss", "vector database", "vector search"],
        "hybrid_search": ["hybrid search", "bm25", "keyword search", "lexical search"],
        "python": ["python", "py", "python programming"],
        "evaluation": ["evaluation frameworks for ranking systems", "evaluation frameworks", "ranking systems", "ndcg", "mrr", "map", "ranking evaluation", "evaluation metrics"]
    }
    
    nice_to_have_categories = {
        "llm_fine_tuning": ["llm fine-tuning", "fine-tuning", "lora", "qlora", "peft", "parameter-efficient fine-tuning", "fine tuning"],
        "learning_to_rank": ["learning-to-rank", "learning to rank", "ltr", "xgboost", "lightgbm", "lambdamart"],
        "distributed_systems": ["distributed systems", "spark", "hadoop", "kubernetes", "distributed databases", "pyspark", "kafka"],
        "inference_opt": ["large-scale inference optimization", "inference optimization", "onnx", "tensorrt", "quantization", "model compression", "inference engine"],
        "open_source": ["open-source contributions", "open-source", "open source", "github contributions"],
        "hr_tech": ["hr-tech", "recruiting tech", "marketplace products", "talent intelligence", "marketplace", "hr tech", "recruiting technology"]
    }

    proficiency_map = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}
    
    must_have_matches = set()
    nice_to_have_matches = set()
    must_have_proficiencies = []
    
    total_endorsements = 0.0
    total_duration = 0.0
    proficiency_weighted_endorsements = 0.0
    proficiency_weighted_duration = 0.0
    
    for s in skills_list:
        if isinstance(s, dict):
            name = s.get("name", "")
            prof_str = s.get("proficiency", "beginner").lower()
            prof_num = proficiency_map.get(prof_str, 1)
            endorsements = float(s.get("endorsements") or 0.0)
            duration = float(s.get("duration_months") or 0.0)
        else:
            name = str(s)
            prof_num = 2
            endorsements = 0.0
            duration = 0.0
            
        name_lower = name.lower().strip()
        
        total_endorsements += endorsements
        total_duration += duration
        proficiency_weighted_endorsements += prof_num * endorsements
        proficiency_weighted_duration += prof_num * duration
        
        # Check must-have
        for cat, keywords in must_have_categories.items():
            if name_lower in keywords or any(k == name_lower for k in keywords) or (len(name_lower) > 3 and name_lower in keywords):
                must_have_matches.add(cat)
                must_have_proficiencies.append(prof_num)
                
        # Check nice-to-have
        for cat, keywords in nice_to_have_categories.items():
            if name_lower in keywords or any(k == name_lower for k in keywords):
                nice_to_have_matches.add(cat)
                
    must_have_count = len(must_have_matches)
    must_have_proficiency_avg = sum(must_have_proficiencies) / len(must_have_proficiencies) if must_have_proficiencies else 0.0
    nice_to_have_count = len(nice_to_have_matches)
    
    return (
        must_have_count, must_have_proficiency_avg, nice_to_have_count,
        proficiency_weighted_endorsements, proficiency_weighted_duration
    )

def check_spacy_experience(doc):
    action_verbs = {"build", "design", "implement", "deploy", "ship", "develop", "create", "launch", 
                    "optimize", "scale", "engineer", "code", "write", "maintain", "architect", "lead"}
    
    ml_objects = {"retrieval", "search", "recommendation", "recommender", "ranker", "ranking", "matching", 
                  "indexing", "model", "pipeline", "platform", "system", "infrastructure", "architecture", 
                  "database", "index", "algorithm", "engine"}
                  
    has_production_ml = False
    has_ranking_search_rec = False
    
    for token in doc:
        lemma = token.lemma_.lower()
        if token.pos_ == "VERB" and lemma in action_verbs:
            for child in token.children:
                if child.dep_ == "dobj":
                    child_text = child.lemma_.lower()
                    if child_text in ml_objects or any(term in child.text.lower() for term in ["search", "ranking", "retrieval", "recommend"]):
                        subtree_text = "".join([t.text.lower() for t in child.subtree])
                        if any(term in subtree_text for term in ["search", "ranking", "recommender", "recommendation", "retrieval", "matcher"]):
                            has_ranking_search_rec = True
                        if any(term in subtree_text for term in ["ml", "ai", "model", "pipeline", "predict", "neural", "deep learning"]):
                            has_production_ml = True
                
                elif child.dep_ == "prep":
                    for prep_child in child.children:
                        if prep_child.dep_ == "pobj":
                            pobj_text = prep_child.lemma_.lower()
                            if pobj_text in ml_objects or any(term in prep_child.text.lower() for term in ["search", "ranking", "retrieval", "recommend"]):
                                subtree_text = "".join([t.text.lower() for t in prep_child.subtree])
                                if any(term in subtree_text for term in ["search", "ranking", "recommender", "recommendation", "retrieval", "matcher"]):
                                    has_ranking_search_rec = True
                                if any(term in subtree_text for term in ["ml", "ai", "model", "pipeline", "predict", "neural", "deep learning"]):
                                    has_production_ml = True
                                    
    # Backup keyword fallback check if verb parsing missed it
    text_lower = doc.text.lower()
    if not has_ranking_search_rec:
        if any(term in text_lower for term in ["hybrid search", "vector search", "dense retrieval", "learning-to-rank", "recommender system"]):
            has_ranking_search_rec = True
            
    if not has_production_ml:
        if any(term in text_lower for term in ["production", "deploy", "scale", "infrastructure"]) and any(term in text_lower for term in ["ml", "model", "neural", "nlp"]):
            has_production_ml = True

    return has_production_ml, has_ranking_search_rec

def extract_all_features(cand: dict, doc, blacklist_ids: set) -> dict:
    profile = cand.get("profile") or {}
    career_history = cand.get("career_history") or []
    skills = cand.get("skills") or []
    education = cand.get("education") or []
    certifications = cand.get("certifications") or []
    redrob_signals = cand.get("redrob_signals") or {}
    
    # 1. Skill Match (7)
    (
        must_have_skill_count, must_have_proficiency_avg, nice_to_have_count,
        skill_endorsement_weighted, skill_duration_weighted
    ) = classify_skills(skills)
    
    assessment_scores = redrob_signals.get("skill_assessment_scores") or {}
    skill_assessment_avg = sum(assessment_scores.values()) / len(assessment_scores) if assessment_scores else 0.0
    
    # Authenticity: ratio of authentic skills (not anomalous) to total skills
    expert_skills_count = sum(1 for s in skills if (s.get("proficiency") or "").lower() == "expert")
    anomalous_skills_count = 0
    for s in skills:
        prof = (s.get("proficiency") or "").lower()
        dur = float(s.get("duration_months") or 0.0)
        endors = float(s.get("endorsements") or 0.0)
        if prof in ("expert", "advanced") and dur == 0.0:
            anomalous_skills_count += 1
        elif prof == "expert" and endors == 0.0 and dur > 0.0:
            anomalous_skills_count += 1
    
    skill_authenticity = 1.0 - (anomalous_skills_count / len(skills)) if skills else 1.0
    
    # 2. Career Analysis (9)
    years_of_experience = float(profile.get("years_of_experience") or 0.0)
    
    # years_in_target_range (continuous bell/trapezoid peaked at 5-9y)
    if years_of_experience < 5.0:
        years_in_target_range = years_of_experience / 5.0
    elif 5.0 <= years_of_experience <= 9.0:
        years_in_target_range = 1.0
    else:
        years_in_target_range = max(0.0, 1.0 - (years_of_experience - 9.0) / 6.0)

    # consulting list
    consulting_firms = {
        "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", 
        "tech mahindra", "hcl", "lti", "mindtree", "deloitte", "pwc", "ey", "kpmg"
    }
    
    total_jobs = len(career_history)
    consulting_jobs_count = 0
    product_company_jobs_count = 0
    
    for job in career_history:
        comp = str(job.get("company") or "").lower()
        ind = str(job.get("industry") or "").lower()
        is_consulting = any(firm in comp for firm in consulting_firms) or "consulting" in ind or "it services" in ind
        if is_consulting:
            consulting_jobs_count += 1
        else:
            product_company_jobs_count += 1
            
    consulting_only = 1.0 if total_jobs > 0 and consulting_jobs_count == total_jobs else 0.0
    has_product_company_exp = 1.0 if product_company_jobs_count > 0 else 0.0
    
    # Production ML & Ranking search rec exp (via spaCy)
    has_production_ml_exp, has_ranking_search_rec_exp = check_spacy_experience(doc)
    has_production_ml_exp = 1.0 if has_production_ml_exp else 0.0
    has_ranking_search_rec_exp = 1.0 if has_ranking_search_rec_exp else 0.0
    
    # Career tenure average
    job_durations = [float(job.get("duration_months") or 0.0) for job in career_history]
    career_tenure_avg = sum(job_durations) / len(job_durations) if job_durations else 0.0
    
    # Title relevance
    # AI/ML/Search titles get high score, standard soft/data get moderate, research gets low, others zero
    current_title = str(profile.get("current_title") or "").lower()
    title_relevance = 0.0
    if any(term in current_title for term in ["ai", "ml", "machine learning", "search", "retrieval", "nlp", "ranking"]):
        title_relevance = 1.0
    elif any(term in current_title for term in ["data scientist", "data engineer", "backend", "software"]):
        title_relevance = 0.7
    elif any(term in current_title for term in ["research", "postdoc", "phd", "academic", "graduate"]):
        title_relevance = 0.3
        
    # Career trajectory score (simplistic progression check)
    # Check if they went from smaller to larger responsibilities or backend to ML
    career_trajectory_score = 0.5
    if len(career_history) >= 2:
        # Check if first job title is "junior" or "associate" and current is "senior" or "lead"
        first_title = str(career_history[-1].get("title") or "").lower()
        if "junior" in first_title or "associate" in first_title or "intern" in first_title:
            if "senior" in current_title or "lead" in current_title or "head" in current_title or "principal" in current_title:
                career_trajectory_score = 1.0
        # If they transitioned from non-ML (e.g. software engineer) to ML (e.g. machine learning engineer)
        if not any(term in first_title for term in ["ml", "ai", "machine learning", "data scientist"]):
            if any(term in current_title for term in ["ml", "ai", "machine learning", "data scientist"]):
                career_trajectory_score = 0.9

    # 3. Location/Logistics (5)
    country = str(profile.get("country") or "").lower()
    is_india = 1.0 if "india" in country else 0.0
    
    loc = str(profile.get("location") or "").lower()
    is_preferred_city = 1.0 if ("pune" in loc or "noida" in loc) else 0.0
    
    willing_to_relocate = 1.0 if redrob_signals.get("willing_to_relocate", False) else 0.0
    
    preferred_work_mode = str(redrob_signals.get("preferred_work_mode") or "").lower()
    work_mode_match = 1.0 if (preferred_work_mode in ("hybrid", "onsite", "flexible")) else 0.0
    
    notice_period_days = float(redrob_signals.get("notice_period_days") or 90.0)
    if notice_period_days <= 30:
        notice_period_score = 1.0
    elif notice_period_days <= 60:
        notice_period_score = 0.7
    elif notice_period_days <= 90:
        notice_period_score = 0.4
    else:
        notice_period_score = 0.1

    # 4. Behavioral Signals (8)
    recruiter_response_rate = float(redrob_signals.get("recruiter_response_rate") or 0.0)
    
    # Days since last active (cutoff date June 1, 2026)
    last_active_str = redrob_signals.get("last_active_date") or ""
    days_since_last_active = 365.0
    if last_active_str:
        active_m = parse_date_to_months(last_active_str)
        cutoff_m = parse_date_to_months("2026-06-01")
        if cutoff_m > active_m:
            days_since_last_active = (cutoff_m - active_m) * 30.0 # crude approximation
            
    is_open_to_work = 1.0 if redrob_signals.get("open_to_work_flag", False) else 0.0
    interview_completion_rate = float(redrob_signals.get("interview_completion_rate") or 0.0)
    offer_acceptance_rate = float(redrob_signals.get("offer_acceptance_rate") or 0.0)
    avg_response_time_hours = float(redrob_signals.get("avg_response_time_hours") or -1.0)
    profile_completeness = float(redrob_signals.get("profile_completeness_score") or 0.0)
    
    # engagement composite
    active_factor = 1.0 - min(days_since_last_active, 180.0) / 180.0
    engagement_composite = (
        0.4 * recruiter_response_rate +
        0.3 * interview_completion_rate +
        0.2 * offer_acceptance_rate +
        0.1 * active_factor
    )

    # 5. Quality Signals (6)
    github_activity_score = float(redrob_signals.get("github_activity_score") or -1.0)
    saved_by_recruiters = float(redrob_signals.get("saved_by_recruiters_30d") or 0.0)
    
    edu_tiers = [e.get("tier") or "tier_4" for e in education]
    tier_map = {"tier_1": 3, "tier_2": 2, "tier_3": 1, "tier_4": 0}
    education_tier = max([tier_map.get(t, 0) for t in edu_tiers]) if edu_tiers else 0
    
    has_relevant_certifications = 0.0
    for cert in certifications:
        cert_name = str(cert if isinstance(cert, str) else cert.get("name", "")).lower()
        if any(term in cert_name for term in ["aws", "tensorflow", "cloud", "google", "deeplearning", "coursera", "nvidia"]):
            has_relevant_certifications = 1.0
            break
            
    endorsements_received = float(redrob_signals.get("endorsements_received") or 0.0)
    search_appearance_30d = float(redrob_signals.get("search_appearance_30d") or 0.0)

    # 6. Anomaly Detection (5)
    honeypot_score, breakdown, timeline_impossibility_score, expert_inflation_score = score_honeypot_heuristics(cand, blacklist_ids)
    
    # keyword stuffer score: based on having excessive skills but short history
    skill_count = len(skills)
    career_desc_words = sum(len(str(job.get("description") or "").split()) for job in career_history)
    if career_desc_words > 0:
        keyword_stuffer_score = max(0.0, (skill_count / (career_desc_words / 50.0)) - 1.0)
        # cap at 1.0
        keyword_stuffer_score = min(keyword_stuffer_score, 1.0)
    else:
        keyword_stuffer_score = 1.0 if skill_count > 10 else 0.0
        
    # skill career consistency: fraction of skills mentioned in descriptions
    mentioned_skills = 0
    for s in skills:
        name = str(s.get("name") if isinstance(s, dict) else s).lower().strip()
        found = False
        for job in career_history:
            desc = str(job.get("description") or "").lower()
            if name in desc:
                found = True
                break
        if found:
            mentioned_skills += 1
    skill_career_consistency = mentioned_skills / len(skills) if skills else 1.0

    features = {
        "must_have_skill_count": must_have_skill_count,
        "must_have_proficiency_avg": must_have_proficiency_avg,
        "nice_to_have_count": nice_to_have_count,
        "skill_endorsement_weighted": skill_endorsement_weighted,
        "skill_duration_weighted": skill_duration_weighted,
        "skill_assessment_avg": skill_assessment_avg,
        "skill_authenticity": skill_authenticity,
        
        "years_of_experience": years_of_experience,
        "years_in_target_range": years_in_target_range,
        "has_product_company_exp": has_product_company_exp,
        "has_production_ml_exp": has_production_ml_exp,
        "has_ranking_search_rec_exp": has_ranking_search_rec_exp,
        "career_tenure_avg": career_tenure_avg,
        "consulting_only": consulting_only,
        "title_relevance": title_relevance,
        "career_trajectory_score": career_trajectory_score,
        
        "is_india": is_india,
        "is_preferred_city": is_preferred_city,
        "willing_to_relocate": willing_to_relocate,
        "work_mode_match": work_mode_match,
        "notice_period_score": notice_period_score,
        
        "recruiter_response_rate": recruiter_response_rate,
        "days_since_last_active": days_since_last_active,
        "is_open_to_work": is_open_to_work,
        "interview_completion_rate": interview_completion_rate,
        "offer_acceptance_rate": offer_acceptance_rate,
        "avg_response_time_hours": avg_response_time_hours,
        "profile_completeness": profile_completeness,
        "engagement_composite": engagement_composite,
        
        "github_activity_score": github_activity_score,
        "saved_by_recruiters": saved_by_recruiters,
        "education_tier": education_tier,
        "has_relevant_certifications": has_relevant_certifications,
        "endorsements_received": endorsements_received,
        "search_appearance_30d": search_appearance_30d,
        
        "honeypot_score": honeypot_score,
        "keyword_stuffer_score": keyword_stuffer_score,
        "skill_career_consistency": skill_career_consistency,
        "timeline_impossibility_score": timeline_impossibility_score,
        "expert_inflation_score": expert_inflation_score
    }
    
    return features

def evaluate_target_waterfall(cand: dict, features: dict, blacklist_ids: set) -> int:
    cid = cand.get("candidate_id")
    profile = cand.get("profile") or {}
    career_history = cand.get("career_history") or []
    skills = cand.get("skills") or []
    redrob_signals = cand.get("redrob_signals") or {}
    
    # ----------------------------------------------------
    # Step A: Tier 0 Dealbreakers
    # ----------------------------------------------------
    
    # 1. The Honeypot
    if cid in blacklist_ids:
        return 0
        
    # 2. The Academic Trap: ALL titles contain research/academic/postdoc/phd/graduate AND NONE contain engineer/developer
    titles = [str(job.get("title") or "").lower() for job in career_history]
    curr_title = str(profile.get("current_title") or "").lower()
    if curr_title:
        titles.append(curr_title)
        
    if len(titles) > 0:
        all_academic = all(any(term in t for term in ["research", "academic", "postdoc", "phd", "graduate"]) for t in titles)
        none_engineer = all(not any(term in t for term in ["engineer", "developer"]) for t in titles)
        if all_academic and none_engineer:
            return 0

    # 3. The Wrapper Tourist: LLM wrapper skills (langchain, openai, prompt engineering) duration <12m AND 0 foundational ML skills (xgboost, scikit-learn, retrieval, ranking)
    has_wrapper = False
    wrapper_short = True
    foundational_ml_count = 0
    
    for s in skills:
        name = str(s.get("name") if isinstance(s, dict) else s).lower().strip()
        dur = float(s.get("duration_months") or 0.0) if isinstance(s, dict) else 0.0
        
        if any(term in name for term in ["langchain", "openai", "prompt engineering", "prompt-engineering"]):
            has_wrapper = True
            if dur >= 12.0:
                wrapper_short = False
                
        if any(term in name for term in ["xgboost", "scikit-learn", "scikit", "sklearn", "retrieval", "ranking", "recommender", "hybrid search", "vector database"]):
            foundational_ml_count += 1
            
    if has_wrapper and wrapper_short and foundational_ml_count == 0:
        return 0

    # 4. The Hands-Off Architect: Current title contains architect/manager/director AND duration_months >18 AND github activity low/missing
    current_job = None
    for job in career_history:
        if job.get("is_current", False):
            current_job = job
            break
    
    if current_job:
        ctitle = str(current_job.get("title") or "").lower()
        cdur = float(current_job.get("duration_months") or 0.0)
    else:
        ctitle = curr_title
        cdur = 0.0
        
    if any(term in ctitle for term in ["architect", "manager", "director"]) and cdur > 18.0:
        github_score = float(redrob_signals.get("github_activity_score") or -1.0)
        if github_score <= 2.0: # missing or low
            return 0

    # 5. Inactive/Wrong Domain: Inactive for >6 months OR 0 relevant ML skills
    if features["days_since_last_active"] > 180.0:
        return 0
        
    # Check ML skills domain
    ml_keywords = ["machine learning", "ml", "deep learning", "neural network", "pytorch", "tensorflow", 
                   "nlp", "retrieval", "search", "ranking", "recommender", "classification", "scikit-learn", 
                   "xgboost", "vector", "embeddings", "llm", "transformers", "cross-encoder", "bi-encoder"]
    has_ml_skill = False
    for s in skills:
        name = str(s.get("name") if isinstance(s, dict) else s).lower().strip()
        if any(term in name for term in ml_keywords):
            has_ml_skill = True
            break
    if not has_ml_skill:
        return 0

    # ----------------------------------------------------
    # Step B: The Scoring Waterfall
    # ----------------------------------------------------
    
    # Return 4 (Perfect / ~0.5-1%):
    if (
        features["must_have_skill_count"] == 5 and
        4.0 <= features["years_of_experience"] <= 12.0 and
        features["has_product_company_exp"] == 1.0 and
        features["has_ranking_search_rec_exp"] == 1.0 and
        features["is_india"] == 1.0 and
        features["notice_period_score"] >= 0.7
    ):
        return 4

    # Return 3 (Strong / ~2-5%):
    if (
        features["must_have_skill_count"] >= 3 and
        features["has_production_ml_exp"] == 1.0 and
        features["is_india"] == 1.0 and
        features["notice_period_score"] >= 0.7 and
        (features["engagement_composite"] >= 0.4 or features["is_open_to_work"] == 1.0)
    ):
        return 3

    # Return 2 (Moderate / ~10-15%):
    if (
        features["must_have_skill_count"] >= 1 and
        (features["has_production_ml_exp"] == 1.0 or features["years_of_experience"] >= 3.0) and
        features["engagement_composite"] >= 0.25
    ):
        return 2

    # Return 1 (Weak / ~20-30%):
    if (
        features["must_have_skill_count"] >= 0 and
        (features["consulting_only"] == 1.0 or features["years_of_experience"] > 1.0)
    ):
        return 1

    return 0

def main():
    print("Loading spaCy model en_core_web_sm ...")
    nlp = spacy.load("en_core_web_sm")
    print("spaCy model loaded.")
    
    # Load blacklist
    blacklist_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/artifacts/honeypot_blacklist.json")
    if blacklist_path.exists():
        with open(blacklist_path, "r") as f:
            blacklist_ids = set(json.load(f))
    else:
        blacklist_ids = set()
    print(f"Loaded {len(blacklist_ids)} blacklist candidate IDs.")
    
    # Load sample candidates
    sample_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/data/sample_candidates.json")
    with open(sample_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)
        
    print(f"Loaded {len(candidates)} sample candidates.")
    
    # Gather texts for spaCy processing
    texts = []
    for cand in candidates:
        profile = cand.get("profile") or {}
        summary = profile.get("summary") or ""
        headline = profile.get("headline") or ""
        
        career_history = cand.get("career_history") or []
        descriptions = [job.get("description") or "" for job in career_history]
        
        # Concatenate summary, headline, and career history descriptions
        full_text = f"{headline}. {summary}. " + " ".join(descriptions)
        texts.append(full_text)
        
    print("Running spacy processing pipeline ...")
    t0 = time.time()
    docs = list(nlp.pipe(texts, batch_size=50, n_process=1, disable=["ner"]))
    print(f"Processed {len(docs)} docs in {time.time() - t0:.2f}s.")
    
    rows = []
    tiers = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    
    for cand, doc in zip(candidates, docs):
        feats = extract_all_features(cand, doc, blacklist_ids)
        tier = evaluate_target_waterfall(cand, feats, blacklist_ids)
        
        # Add original redrob signals
        sig = cand.get("redrob_signals") or {}
        for key, val in sig.items():
            if isinstance(val, dict):
                # Flatten simple dicts like expected_salary_range_inr_lpa or skill_assessment_scores
                for subkey, subval in val.items():
                    feats[f"sig_{key}_{subkey}"] = subval
            else:
                feats[f"sig_{key}"] = val
                
        feats["candidate_id"] = cand["candidate_id"]
        feats["target_relevance_tier"] = tier
        tiers[tier] += 1
        rows.append(feats)
        
    df = pd.DataFrame(rows)
    print("\nFeature Matrix Shape:", df.shape)
    print("Tiers distribution:")
    for tier, count in tiers.items():
        pct = (count / len(candidates)) * 100
        print(f"  Tier {tier}: {count} ({pct:.1f}%)")
        
    # Save a test csv
    out_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/scratch/test_candidate_features.csv")
    df.to_csv(out_path, index=False)
    print(f"\nSaved test CSV to {out_path}")

if __name__ == "__main__":
    main()
