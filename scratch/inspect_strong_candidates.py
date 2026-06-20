import json
import re
from pathlib import Path

# Reuse matching lists
must_have_categories = {
    "retrieval": ["embeddings-based retrieval systems", "sentence-transformers", "embeddings-based retrieval", "retrieval systems", "embeddings retrieval", "dense retrieval", "information retrieval", "retrieval", "embeddings", "sentence transformers", "dense passage retrieval", "dpr", "rag", "retrieval-augmented generation", "semantic search", "semantic retrieval"],
    "vector_db": ["vector databases", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss", "vector database", "vector search", "chromadb", "chroma db", "milvus db", "weaviate db", "pinecone db"],
    "hybrid_search": ["hybrid search", "bm25", "keyword search", "lexical search", "hybrid retrieval"],
    "python": ["python", "python programming"],
    "evaluation": ["evaluation frameworks for ranking systems", "evaluation frameworks", "ranking systems", "ndcg", "mrr", "map", "ranking evaluation", "evaluation metrics", "mean reciprocal rank", "normalized discounted cumulative gain", "mean average precision", "learning-to-rank evaluation", "ranking metrics", "evaluation framework", "eval frameworks"]
}

def parse_date_to_months(date_str: str) -> float:
    if not date_str:
        return 0.0
    try:
        parts = str(date_str).split("T")[0].split("-")
        return int(parts[0]) * 12 + (int(parts[1]) if len(parts) > 1 else 1)
    except Exception:
        return 0.0

def classify_skills(skills_list, full_text_lower):
    must_have_matches = set()
    for s in skills_list:
        name = s.get("name") if isinstance(s, dict) else str(s)
        name_lower = str(name).lower().strip()
        for cat, keywords in must_have_categories.items():
            if name_lower in keywords or any(k == name_lower for k in keywords):
                must_have_matches.add(cat)
                
    for cat, keywords in must_have_categories.items():
        if cat not in must_have_matches:
            for kw in keywords:
                if len(kw) <= 4:
                    if re.search(r'\b' + re.escape(kw) + r'\b', full_text_lower):
                        must_have_matches.add(cat)
                        break
                else:
                    if kw in full_text_lower:
                        must_have_matches.add(cat)
                        break
                        
    if "python" not in must_have_matches:
        if re.search(r'\bpython\b', full_text_lower) or re.search(r'\bpy\b', full_text_lower):
            must_have_matches.add("python")
            
    return len(must_have_matches)

def main():
    candidates_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/data/candidates.jsonl")
    candidates = []
    with open(candidates_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 2000:
                break
            candidates.append(json.loads(line))
            
    print("Inspecting near-misses for Tier 3 and 4:")
    for cand in candidates:
        profile = cand.get("profile") or {}
        summary = profile.get("summary") or ""
        headline = profile.get("headline") or ""
        career_history = cand.get("career_history") or []
        descriptions = [job.get("description") or "" for job in career_history]
        full_text = f"{headline}. {summary}. " + " ".join(descriptions)
        full_text_lower = full_text.lower()
        
        must_have_count = classify_skills(cand.get("skills", []), full_text_lower)
        
        if must_have_count >= 3:
            # Let's see why they aren't Tier 4 or 3
            years_exp = float(profile.get("years_of_experience") or 0.0)
            country = str(profile.get("country") or "").lower()
            is_india = "india" in country
            
            consulting_firms = {"tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", "tech mahindra", "hcl", "lti", "mindtree", "deloitte", "pwc", "ey", "kpmg"}
            consulting_jobs = 0
            for job in career_history:
                comp = str(job.get("company") or "").lower()
                ind = str(job.get("industry") or "").lower()
                if any(firm in comp for firm in consulting_firms) or "consulting" in ind or "it services" in ind:
                    consulting_jobs += 1
            has_product_exp = consulting_jobs < len(career_history)
            
            has_prod_ml = False
            if any(term in full_text_lower for term in ["production", "deploy", "scale", "infrastructure", "pipeline", "shipped"]) and any(term in full_text_lower for term in ["ml", "model", "neural", "nlp", "predict"]):
                has_prod_ml = True
                
            has_rank_search_rec = False
            if any(term in full_text_lower for term in ["hybrid search", "vector search", "dense retrieval", "learning-to-rank", "recommender system", "recommendation system", "search engine", "ranking system", "ranking engine"]):
                has_rank_search_rec = True
                
            signals = cand.get("redrob_signals") or {}
            notice = float(signals.get("notice_period_days") or 90.0)
            notice_score = 1.0 if notice <= 30 else (0.7 if notice <= 60 else (0.4 if notice <= 90 else 0.1))
            
            last_active_str = signals.get("last_active_date") or ""
            days_inactive = 365.0
            if last_active_str:
                active_m = parse_date_to_months(last_active_str)
                cutoff_m = parse_date_to_months("2026-06-01")
                if cutoff_m > active_m:
                    days_inactive = (cutoff_m - active_m) * 30.0
            
            recruiter_rate = float(signals.get("recruiter_response_rate") or 0.0)
            interview_rate = float(signals.get("interview_completion_rate") or 0.0)
            offer_rate = float(signals.get("offer_acceptance_rate") or 0.0)
            active_factor = 1.0 - min(days_inactive, 180.0) / 180.0
            engagement = 0.4 * recruiter_rate + 0.3 * interview_rate + 0.2 * offer_rate + 0.1 * active_factor
            open_to_work = signals.get("open_to_work_flag", False)
            
            print(f"\nID: {cand['candidate_id']} | Skills Count: {must_have_count}/5")
            print(f"  Exp: {years_exp} | Is India: {is_india} | Has Product Exp: {has_product_exp}")
            print(f"  Prod ML: {has_prod_ml} | Rank/Search/Rec Exp: {has_rank_search_rec}")
            print(f"  Notice Period: {notice} days (score={notice_score})")
            print(f"  Engagement Composite: {engagement:.2f} | Open to Work: {open_to_work}")
            print(f"  Inactive Days: {days_inactive:.1f}")

if __name__ == "__main__":
    main()
