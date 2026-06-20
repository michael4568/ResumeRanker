"""
Layer 3 – Feature Engineering & LTR Target Generation
======================================================
Processes raw candidate records from data/candidates.jsonl, extracts 40 numerical and
categorical features, flattens all original redrob_signals into columns, executes the
target relevance tier (0-4) waterfall labeling logic, and outputs candidate_features.csv.

Utilizes spaCy en_core_web_lg in parallel (nlp.pipe) for active verb-object matching
to verify production ML and search/ranking/recommendation experience.
"""

import os
import sys
import json
import time
import re
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import spacy

# ---------------------------------------------------------------------------
# Constants & Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CANDIDATES_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
DEFAULT_SAMPLE_PATH = PROJECT_ROOT / "data" / "sample_candidates.json"
DEFAULT_BLACKLIST_PATH = PROJECT_ROOT / "artifacts" / "honeypot_blacklist.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "candidate_features.csv"

# Consulting/Services Firms list for company classification
CONSULTING_FIRMS = {
    "tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", 
    "tech mahindra", "hcl", "lti", "mindtree", "deloitte", "pwc", "ey", "kpmg",
    "wipro limited", "tata consultancy services", "cognizant technology solutions",
    "infosys limited", "accenture services"
}

# Skill Categorization for Feature Mapping
MUST_HAVE_CATEGORIES = {
    "retrieval": [
        "embeddings-based retrieval systems", "sentence-transformers", "embeddings-based retrieval", 
        "retrieval systems", "embeddings retrieval", "dense retrieval", "information retrieval", 
        "retrieval", "embeddings", "sentence transformers", "dense passage retrieval", "dpr", 
        "rag", "retrieval-augmented generation", "semantic search", "semantic retrieval"
    ],
    "vector_db": [
        "vector databases", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", 
        "faiss", "vector database", "vector search", "chromadb", "chroma db", "milvus db", 
        "weaviate db", "pinecone db"
    ],
    "hybrid_search": [
        "hybrid search", "bm25", "keyword search", "lexical search", "hybrid retrieval"
    ],
    "python": [
        "python", "python programming"
    ],
    "evaluation": [
        "evaluation frameworks for ranking systems", "evaluation frameworks", "ranking systems", 
        "ndcg", "mrr", "map", "ranking evaluation", "evaluation metrics", "mean reciprocal rank", 
        "normalized discounted cumulative gain", "mean average precision", "learning-to-rank evaluation", 
        "ranking metrics", "evaluation framework", "eval frameworks"
    ]
}

NICE_TO_HAVE_CATEGORIES = {
    "llm_fine_tuning": [
        "llm fine-tuning", "fine-tuning", "lora", "qlora", "peft", 
        "parameter-efficient fine-tuning", "fine tuning"
    ],
    "learning_to_rank": [
        "learning-to-rank", "learning to rank", "ltr", "xgboost", "lightgbm", "lambdamart"
    ],
    "distributed_systems": [
        "distributed systems", "spark", "hadoop", "kubernetes", "distributed databases", "pyspark", "kafka"
    ],
    "inference_opt": [
        "large-scale inference optimization", "inference optimization", "onnx", "tensorrt", 
        "quantization", "model compression", "inference engine"
    ],
    "open_source": [
        "open-source contributions", "open-source", "open source", "github contributions"
    ],
    "hr_tech": [
        "hr-tech", "recruiting tech", "marketplace products", "talent intelligence", "marketplace", 
        "hr tech", "recruiting technology"
    ]
}

# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def parse_date_to_months(date_str: str) -> float:
    """Convert YYYY-MM-DD or YYYY-MM to absolute months."""
    if not date_str:
        return 0.0
    try:
        parts = str(date_str).split("T")[0].split("-")
        year = int(parts[0])
        month = int(parts[1]) if len(parts) > 1 else 1
        return year * 12 + month
    except (ValueError, IndexError, AttributeError):
        return 0.0

def filter_relevant_sentences(text: str) -> str:
    """Filters only sentences containing ML, AI, retrieval, search, ranking, or deployment keywords."""
    if not text:
        return ""
    # Split text into sentences using simple punctuation checks
    sentences = re.split(r'(?<=[.!?])\s+', text)
    relevant_sentences = []
    keywords = {"ml", "ai", "search", "rank", "retriev", "recommend", "shipped", "deploy", "implement", "built", "model", "pipeline", "platform", "production", "vector", "embedding", "ndcg", "mrr", "map", "rag", "dense", "hybrid"}
    for sent in sentences:
        sent_lower = sent.lower()
        if any(kw in sent_lower for kw in keywords):
            relevant_sentences.append(sent.strip())
    return " ".join(relevant_sentences)

def score_honeypot_heuristics(cand: dict) -> tuple[float, float, float]:
    """
    Computes Layer 4 impossibility rules:
    returns (honeypot_score, timeline_impossibility, expert_inflation_score).
    """
    score = 0.0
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
                timeline_violation_found = True
                timeline_impossibility = 1.0

    # Rule 2: Experience Over-Fabrication (+0.40)
    if years_exp > 2.0:
        actual_years = total_career_months / 12.0
        if actual_years > 0 and years_exp > (1.5 * actual_years):
            score += 0.40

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

    # Rule 4: Salary Range Inverted (+0.10 booster)
    salary = redrob_signals.get("expected_salary_range_inr_lpa") or {}
    sal_min = float(salary.get("min") or 0.0)
    sal_max = float(salary.get("max") or 0.0)
    if sal_min > 0 and sal_max > 0 and sal_min > sal_max:
        score += 0.10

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
                break

    # Rule 6: Signup After Last Active (+0.10 booster)
    signup_date = redrob_signals.get("signup_date") or ""
    last_active = redrob_signals.get("last_active_date") or ""
    if signup_date and last_active and signup_date > last_active:
        score += 0.10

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

    # Rule 8: Assessment Gap (+0.20)
    if expert_count >= 5 and len(assessment_scores) == 0:
        score += 0.20

    return score, timeline_impossibility, expert_inflation

def classify_skills(skills_list, full_text_lower):
    """
    Categorizes skills into must-have and nice-to-have, and computes
    proficiency-weighted endorsements and durations.
    """
    proficiency_map = {"beginner": 1, "intermediate": 2, "advanced": 3, "expert": 4}
    
    must_have_matches = set()
    nice_to_have_matches = set()
    must_have_proficiencies = []
    
    proficiency_weighted_endorsements = 0.0
    proficiency_weighted_duration = 0.0
    
    # 1. Scan candidate explicit skills list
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
        
        proficiency_weighted_endorsements += prof_num * endorsements
        proficiency_weighted_duration += prof_num * duration
        
        # Check must-have
        for cat, keywords in MUST_HAVE_CATEGORIES.items():
            if name_lower in keywords or any(k == name_lower for k in keywords):
                must_have_matches.add(cat)
                must_have_proficiencies.append(prof_num)
                
        # Check nice-to-have
        for cat, keywords in NICE_TO_HAVE_CATEGORIES.items():
            if name_lower in keywords or any(k == name_lower for k in keywords):
                nice_to_have_matches.add(cat)
                
    # 2. Back up with textual keyword verification in text fields
    for cat, keywords in MUST_HAVE_CATEGORIES.items():
        if cat not in must_have_matches:
            for kw in keywords:
                if len(kw) <= 4:
                    if re.search(r'\b' + re.escape(kw) + r'\b', full_text_lower):
                        must_have_matches.add(cat)
                        must_have_proficiencies.append(2)
                        break
                else:
                    if kw in full_text_lower:
                        must_have_matches.add(cat)
                        must_have_proficiencies.append(2)
                        break
                        
    if "python" not in must_have_matches:
        if re.search(r'\bpython\b', full_text_lower) or re.search(r'\bpy\b', full_text_lower):
            must_have_matches.add("python")
            must_have_proficiencies.append(2)
            
    for cat, keywords in NICE_TO_HAVE_CATEGORIES.items():
        if cat not in nice_to_have_matches:
            for kw in keywords:
                if len(kw) <= 4:
                    if re.search(r'\b' + re.escape(kw) + r'\b', full_text_lower):
                        nice_to_have_matches.add(cat)
                        break
                else:
                    if kw in full_text_lower:
                        nice_to_have_matches.add(cat)
                        break

    must_have_count = len(must_have_matches)
    must_have_proficiency_avg = sum(must_have_proficiencies) / len(must_have_proficiencies) if must_have_proficiencies else 0.0
    nice_to_have_count = len(nice_to_have_matches)
    
    return (
        must_have_count, must_have_proficiency_avg, nice_to_have_count,
        proficiency_weighted_endorsements, proficiency_weighted_duration
    )

def check_spacy_experience(doc) -> tuple[bool, bool]:
    """
    Uses spaCy Dependency Parser to identify active action verbs linked
    to ML products (production ML) and recommendation/search/ranking systems.
    """
    action_verbs = {
        "build", "design", "implement", "deploy", "ship", "develop", "create", "launch", 
        "optimize", "scale", "engineer", "code", "write", "maintain", "architect", "lead"
    }
    
    ml_objects = {
        "retrieval", "search", "recommendation", "recommender", "ranker", "ranking", "matching", 
        "indexing", "model", "pipeline", "platform", "system", "infrastructure", "architecture", 
        "database", "index", "algorithm", "engine"
    }
    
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
                                    
    # Keyword fallback if dependency parser missed it due to parser errors/sentence structure
    text_lower = doc.text.lower()
    if not has_ranking_search_rec:
        if any(term in text_lower for term in ["hybrid search", "vector search", "dense retrieval", "learning-to-rank", "recommender system", "recommendation system", "search engine", "ranking system", "ranking engine"]):
            has_ranking_search_rec = True
            
    if not has_production_ml:
        if any(term in text_lower for term in ["production", "deploy", "scale", "infrastructure", "pipeline", "shipped"]) and any(term in text_lower for term in ["ml", "model", "neural", "nlp", "predict"]):
            has_production_ml = True

    return has_production_ml, has_ranking_search_rec

# ---------------------------------------------------------------------------
# Feature Extraction Orchestrator
# ---------------------------------------------------------------------------

def extract_all_features(cand: dict, doc, full_text_lower) -> dict:
    """Extracts all 40 target features from candidate JSON and spaCy doc."""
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
    ) = classify_skills(skills, full_text_lower)
    
    assessment_scores = redrob_signals.get("skill_assessment_scores") or {}
    skill_assessment_avg = sum(assessment_scores.values()) / len(assessment_scores) if assessment_scores else 0.0
    
    skill_authenticity = 1.0
    if skills:
        anomalous_skills_count = 0
        for s in skills:
            prof = (s.get("proficiency") or "").lower()
            dur = float(s.get("duration_months") or 0.0)
            endors = float(s.get("endorsements") or 0.0)
            if prof in ("expert", "advanced") and dur == 0.0:
                anomalous_skills_count += 1
            elif prof == "expert" and endors == 0.0 and dur > 0.0:
                anomalous_skills_count += 1
        skill_authenticity = 1.0 - (anomalous_skills_count / len(skills))
    
    # 2. Career Analysis (9)
    years_of_experience = float(profile.get("years_of_experience") or 0.0)
    
    # continuous target range score (peaked at 5-9y)
    if years_of_experience < 5.0:
        years_in_target_range = years_of_experience / 5.0
    elif 5.0 <= years_of_experience <= 9.0:
        years_in_target_range = 1.0
    else:
        # soft penalty up to 15y
        years_in_target_range = max(0.0, 1.0 - (years_of_experience - 9.0) / 6.0)

    total_jobs = len(career_history)
    consulting_jobs_count = 0
    product_company_jobs_count = 0
    
    for job in career_history:
        comp = str(job.get("company") or "").lower()
        ind = str(job.get("industry") or "").lower()
        is_consulting = any(firm in comp for firm in CONSULTING_FIRMS) or "consulting" in ind or "it services" in ind
        if is_consulting:
            consulting_jobs_count += 1
        else:
            product_company_jobs_count += 1
            
    consulting_only = 1.0 if total_jobs > 0 and consulting_jobs_count == total_jobs else 0.0
    has_product_company_exp = 1.0 if product_company_jobs_count > 0 else 0.0
    
    # Production ML & Ranking Search Rec (spaCy parser)
    if doc is not None:
        has_production_ml_exp, has_ranking_search_rec_exp = check_spacy_experience(doc)
    else:
        has_production_ml_exp, has_ranking_search_rec_exp = False, False
    has_production_ml_exp = 1.0 if has_production_ml_exp else 0.0
    has_ranking_search_rec_exp = 1.0 if has_ranking_search_rec_exp else 0.0
    
    job_durations = [float(job.get("duration_months") or 0.0) for job in career_history]
    career_tenure_avg = sum(job_durations) / len(job_durations) if job_durations else 0.0
    
    current_title = str(profile.get("current_title") or "").lower()
    title_relevance = 0.0
    if any(term in current_title for term in ["ai", "ml", "machine learning", "search", "retrieval", "nlp", "ranking"]):
        title_relevance = 1.0
    elif any(term in current_title for term in ["data scientist", "data engineer", "backend", "software"]):
        title_relevance = 0.7
    elif any(term in current_title for term in ["research", "postdoc", "phd", "academic", "graduate"]):
        title_relevance = 0.3
        
    career_trajectory_score = 0.5
    if len(career_history) >= 2:
        first_title = str(career_history[-1].get("title") or "").lower()
        if "junior" in first_title or "associate" in first_title or "intern" in first_title:
            if "senior" in current_title or "lead" in current_title or "head" in current_title or "principal" in current_title:
                career_trajectory_score = 1.0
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
    
    last_active_str = redrob_signals.get("last_active_date") or ""
    days_since_last_active = 365.0
    if last_active_str:
        active_m = parse_date_to_months(last_active_str)
        cutoff_m = parse_date_to_months("2026-06-01")
        if cutoff_m > active_m:
            days_since_last_active = (cutoff_m - active_m) * 30.0
            
    is_open_to_work = 1.0 if redrob_signals.get("open_to_work_flag", False) else 0.0
    interview_completion_rate = float(redrob_signals.get("interview_completion_rate") or 0.0)
    offer_acceptance_rate = float(redrob_signals.get("offer_acceptance_rate") or 0.0)
    avg_response_time_hours = float(redrob_signals.get("avg_response_time_hours") or -1.0)
    profile_completeness = float(redrob_signals.get("profile_completeness_score") or 0.0)
    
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
    honeypot_score, timeline_impossibility_score, expert_inflation_score = score_honeypot_heuristics(cand)
    
    skill_count = len(skills)
    career_desc_words = sum(len(str(job.get("description") or "").split()) for job in career_history)
    if career_desc_words > 0:
        keyword_stuffer_score = min(1.0, max(0.0, (skill_count / (career_desc_words / 50.0)) - 1.0))
    else:
        keyword_stuffer_score = 1.0 if skill_count > 10 else 0.0
        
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

# ---------------------------------------------------------------------------
# Waterfall Target Relevance Labeling
# ---------------------------------------------------------------------------

def evaluate_target_waterfall(cand: dict, features: dict, blacklist_ids: set) -> int:
    """Executes target variable labeling waterfall (relevance tier 0-4)."""
    cid = cand.get("candidate_id")
    profile = cand.get("profile") or {}
    career_history = cand.get("career_history") or []
    skills = cand.get("skills") or []
    redrob_signals = cand.get("redrob_signals") or {}
    
    # ----------------------------------------------------
    # Step A: Tier 0 Dealbreakers (Compute First)
    # ----------------------------------------------------
    
    # 1. The Honeypot
    if cid in blacklist_ids:
        return 0
        
    # 2. The Academic Trap: ALL titles contain academic keywords, NONE contain engineer/developer
    titles = [str(job.get("title") or "").lower() for job in career_history]
    curr_title = str(profile.get("current_title") or "").lower()
    if curr_title:
        titles.append(curr_title)
        
    if len(titles) > 0:
        all_academic = all(any(term in t for term in ["research", "academic", "postdoc", "phd", "graduate"]) for t in titles)
        none_engineer = all(not any(term in t for term in ["engineer", "developer"]) for t in titles)
        if all_academic and none_engineer:
            return 0

    # 3. The Wrapper Tourist: LLM wrapper skills duration <12m AND 0 foundational ML skills
    has_wrapper = False
    wrapper_short = True
    foundational_ml_count = 0
    for s in skills:
        name = s.get("name") if isinstance(s, dict) else str(s)
        name = str(name).lower().strip()
        dur = float(s.get("duration_months") or 0.0) if isinstance(s, dict) else 0.0
        
        if any(term in name for term in ["langchain", "openai", "prompt engineering", "prompt-engineering"]):
            has_wrapper = True
            if dur >= 12.0:
                wrapper_short = False
        if any(term in name for term in ["xgboost", "scikit-learn", "scikit", "sklearn", "retrieval", "ranking", "recommender", "hybrid search", "vector database"]):
            foundational_ml_count += 1
            
    if has_wrapper and wrapper_short and foundational_ml_count == 0:
        return 0

    # 4. The Hands-Off Architect: Architect current title, duration >18m, low/missing github activity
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
        if github_score <= 2.0:
            return 0

    # 5. Inactive/Wrong Domain: Inactive for >6 months OR 0 relevant ML skills
    if features["days_since_last_active"] > 180.0:
        return 0
        
    ml_keywords = ["machine learning", "ml", "deep learning", "neural network", "pytorch", "tensorflow", 
                   "nlp", "retrieval", "search", "ranking", "recommender", "classification", "scikit-learn", 
                   "xgboost", "vector", "embeddings", "llm", "transformers", "cross-encoder", "bi-encoder"]
    has_ml_skill = False
    for s in skills:
        name = s.get("name") if isinstance(s, dict) else str(s)
        name = str(name).lower().strip()
        if any(term in name for term in ml_keywords):
            has_ml_skill = True
            break
    if not has_ml_skill:
        return 0

    # ----------------------------------------------------
    # Step B: The Scoring Waterfall
    # ----------------------------------------------------
    
    # Return 4 (Perfect / ~0.5-1% expected)
    if (
        features["must_have_skill_count"] == 5 and
        4.0 <= features["years_of_experience"] <= 12.0 and
        features["has_product_company_exp"] == 1.0 and
        features["has_ranking_search_rec_exp"] == 1.0 and
        features["is_india"] == 1.0 and
        features["notice_period_score"] >= 0.7
    ):
        return 4

    # Return 3 (Strong / ~2-5% expected)
    # Loosened skill threshold slightly to >=3 and accepted good engagement signals
    if (
        features["must_have_skill_count"] >= 3 and
        features["has_production_ml_exp"] == 1.0 and
        features["is_india"] == 1.0 and
        features["notice_period_score"] >= 0.7 and
        (features["engagement_composite"] >= 0.4 or features["is_open_to_work"] == 1.0)
    ):
        return 3

    # Return 2 (Moderate / ~10-15% expected)
    if (
        features["must_have_skill_count"] >= 1 and
        (features["has_production_ml_exp"] == 1.0 or features["years_of_experience"] >= 3.0) and
        features["engagement_composite"] >= 0.25
    ):
        return 2

    # Return 1 (Weak / ~20-30% expected)
    if (
        features["must_have_skill_count"] >= 0 and
        (features["consulting_only"] == 1.0 or features["years_of_experience"] > 1.0)
    ):
        return 1

    return 0

# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Layer 3 Feature Extraction Pipeline")
    parser.add_argument("--sample", action="store_true", help="Process sample data instead of full candidates")
    args = parser.parse_args()

    # Paths determination
    candidates_path = DEFAULT_SAMPLE_PATH if args.sample else DEFAULT_CANDIDATES_PATH
    output_path = PROJECT_ROOT / "scratch" / "sample_features.csv" if args.sample else DEFAULT_OUTPUT_PATH

    print("=" * 60)
    print(" Layer 3 – Feature Engineering & Target Generation")
    print(f" Source   : {candidates_path}")
    print(f" Output   : {output_path}")
    print("=" * 60)

    # 1. Load Blacklist
    blacklist_ids = set()
    if DEFAULT_BLACKLIST_PATH.exists():
        with open(DEFAULT_BLACKLIST_PATH, "r") as f:
            blacklist_ids = set(json.load(f))
        print(f"[INFO] Loaded {len(blacklist_ids)} blacklisted candidate IDs.")
    else:
        print("[WARN] Blacklist file not found. Running with empty blacklist.")

    # 2. Loading candidates list to memory
    print("[INFO] Loading candidates into memory ...")
    candidates = []
    texts = []
    
    t0 = time.time()
    if args.sample:
        with open(candidates_path, "r", encoding="utf-8") as f:
            candidates = json.load(f)
    else:
        with open(candidates_path, "r", encoding="utf-8") as f:
            for line in f:
                cand = json.loads(line)
                candidates.append(cand)
    print(f"[INFO] Loaded {len(candidates):,} candidates in {time.time() - t0:.1f}s.")

    # 3. Pre-screen dealbreakers to avoid running spaCy on excluded candidates
    print("[INFO] Pre-screening candidates for Tier 0 dealbreakers...")
    survivors_indices = []
    survivors_texts = []
    dealbreaker_features = {}
    dealbreaker_count = 0

    t0 = time.time()
    for idx, cand in enumerate(candidates):
        profile = cand.get("profile") or {}
        headline = profile.get("headline") or ""
        summary = profile.get("summary") or ""
        career = cand.get("career_history") or []
        descriptions = [job.get("description") or "" for job in career]
        
        full_text = f"{headline}. {summary}. " + " ".join(descriptions)
        full_text_lower = full_text.lower()
        
        # Extract features without spacy first (doc=None)
        feats = extract_all_features(cand, None, full_text_lower)
        
        # Check Step A dealbreakers (they do not depend on spacy results!)
        is_dealbreaker = False
        cid = cand.get("candidate_id")
        
        # A.1. Blacklist
        if cid in blacklist_ids:
            is_dealbreaker = True
            
        # A.2. Academic Trap
        if not is_dealbreaker:
            titles = [str(job.get("title") or "").lower() for job in career]
            curr_title = str(profile.get("current_title") or "").lower()
            if curr_title:
                titles.append(curr_title)
            if len(titles) > 0:
                all_academic = all(any(term in t for term in ["research", "academic", "postdoc", "phd", "graduate"]) for t in titles)
                none_engineer = all(not any(term in t for term in ["engineer", "developer"]) for t in titles)
                if all_academic and none_engineer:
                    is_dealbreaker = True
                    
        # A.3. Wrapper Tourist
        if not is_dealbreaker:
            has_wrapper = False
            wrapper_short = True
            foundational_ml_count = 0
            for s in cand.get("skills", []):
                name = s.get("name") if isinstance(s, dict) else str(s)
                name = str(name).lower().strip()
                dur = float(s.get("duration_months") or 0.0) if isinstance(s, dict) else 0.0
                
                if any(term in name for term in ["langchain", "openai", "prompt engineering", "prompt-engineering"]):
                    has_wrapper = True
                    if dur >= 12.0:
                        wrapper_short = False
                if any(term in name for term in ["xgboost", "scikit-learn", "scikit", "sklearn", "retrieval", "ranking", "recommender", "hybrid search", "vector database"]):
                    foundational_ml_count += 1
            if has_wrapper and wrapper_short and foundational_ml_count == 0:
                is_dealbreaker = True
                
        # A.4. Hands-Off Architect
        if not is_dealbreaker:
            current_job = None
            for job in career:
                if job.get("is_current", False):
                    current_job = job
                    break
            ctitle = str(current_job.get("title") or "").lower() if current_job else curr_title
            cdur = float(current_job.get("duration_months") or 0.0) if current_job else 0.0
            if any(term in ctitle for term in ["architect", "manager", "director"]) and cdur > 18.0:
                github_score = float(cand.get("redrob_signals", {}).get("github_activity_score") or -1.0)
                if github_score <= 2.0:
                    is_dealbreaker = True
                    
        # A.5. Inactive/Wrong Domain
        if not is_dealbreaker:
            if feats["days_since_last_active"] > 180.0:
                is_dealbreaker = True
            else:
                ml_keywords = ["machine learning", "ml", "deep learning", "neural network", "pytorch", "tensorflow", 
                               "nlp", "retrieval", "search", "ranking", "recommender", "classification", "scikit-learn", 
                               "xgboost", "vector", "embeddings", "llm", "transformers", "cross-encoder", "bi-encoder"]
                has_ml_skill = False
                for s in cand.get("skills", []):
                    name = s.get("name") if isinstance(s, dict) else str(s)
                    name = str(name).lower().strip()
                    if any(term in name for term in ml_keywords):
                        has_ml_skill = True
                        break
                if not has_ml_skill:
                    is_dealbreaker = True

        if is_dealbreaker:
            dealbreaker_count += 1
            feats["target_relevance_tier"] = 0
            feats["candidate_id"] = cid
            # Flatten signals for this dealbreaker candidate
            sig = cand.get("redrob_signals") or {}
            for key, val in sig.items():
                if isinstance(val, dict):
                    for subkey, subval in val.items():
                        feats[f"sig_{key}_{subkey}"] = subval
                else:
                    feats[f"sig_{key}"] = val
            dealbreaker_features[cid] = feats
        else:
            survivors_indices.append(idx)
            filtered_text = filter_relevant_sentences(full_text)
            if not filtered_text:
                filtered_text = headline or "Software Engineer"
            survivors_texts.append(filtered_text)

    print(f"[INFO] Pre-screen complete in {time.time() - t0:.1f}s: {dealbreaker_count:,} dealbreakers (skipped), {len(survivors_indices):,} survivors (to process).")

    # 4. Load spaCy en_core_web_lg and run pipe ONLY on survivors
    docs = []
    if len(survivors_indices) > 0:
        print("[INFO] Loading spaCy en_core_web_lg model ...")
        t0 = time.time()
        nlp = spacy.load("en_core_web_lg")
        print(f"[INFO] Model loaded in {time.time() - t0:.1f}s.")

        n_proc = min(4, os.cpu_count() or 1)
        print(f"[INFO] Processing survivors with nlp.pipe (batch_size=500, n_process={n_proc}) ...")
        t0 = time.time()
        # Disable components we do not need for structural syntax parsing to save CPU/Memory
        docs = list(nlp.pipe(survivors_texts, batch_size=500, n_process=n_proc, disable=["ner"]))
        elapsed = time.time() - t0
        print(f"[INFO] Processed {len(docs):,} documents in {elapsed:.1f}s ({len(docs)/elapsed:.1f} docs/sec).")

    # 5. Extract features & calculate LTR target relevance tiers for survivors
    print("[INFO] Running feature extraction & target generation waterfall on survivors...")
    survivor_features = {}
    if len(survivors_indices) > 0:
        for idx, doc, text in zip(survivors_indices, docs, survivors_texts):
            cand = candidates[idx]
            text_lower = text.lower()
            feats = extract_all_features(cand, doc, text_lower)
            tier = evaluate_target_waterfall(cand, feats, blacklist_ids)
            
            # Flatten and merge all original redrob signals
            sig = cand.get("redrob_signals") or {}
            for key, val in sig.items():
                if isinstance(val, dict):
                    for subkey, subval in val.items():
                        feats[f"sig_{key}_{subkey}"] = subval
                else:
                    feats[f"sig_{key}"] = val
                    
            feats["candidate_id"] = cand["candidate_id"]
            feats["target_relevance_tier"] = tier
            survivor_features[cand["candidate_id"]] = feats

    # Assemble everything back into the original order
    print("[INFO] Assembling full dataset features...")
    rows = []
    tiers = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    for cand in candidates:
        cid = cand["candidate_id"]
        if cid in dealbreaker_features:
            feats = dealbreaker_features[cid]
        else:
            feats = survivor_features[cid]
        rows.append(feats)
        tiers[feats["target_relevance_tier"]] += 1

    # 6. Save outputs
    print("[INFO] Building pandas DataFrame ...")
    df = pd.DataFrame(rows)
    
    print(f"[INFO] Saving feature matrix to {output_path} ...")
    os.makedirs(output_path.parent, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[INFO] Feature matrix saved successfully: {df.shape}")

    print("\n" + "=" * 60)
    print(" Target Relevance Tier (y-variable) Distribution:")
    print("=" * 60)
    for t in sorted(tiers.keys()):
        count = tiers[t]
        pct = (count / len(candidates)) * 100
        print(f" Tier {t}: {count:>6,} candidates ({pct:6.2f}%)")
    print("=" * 60 + "\n")
    print("Done: Layer 3 complete. Feature engineered dataset ready for model training.")

if __name__ == "__main__":
    main()
