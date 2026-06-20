import json
from pathlib import Path

def main():
    must_have_categories = {
        "retrieval": ["embeddings-based retrieval systems", "sentence-transformers", "embeddings-based retrieval", "retrieval systems", "embeddings retrieval", "dense retrieval", "information retrieval", "retrieval", "embeddings", "sentence transformers"],
        "vector_db": ["vector databases", "pinecone", "weaviate", "qdrant", "milvus", "opensearch", "elasticsearch", "faiss", "vector database", "vector search"],
        "hybrid_search": ["hybrid search", "bm25", "keyword search", "lexical search"],
        "python": ["python", "py", "python programming"],
        "evaluation": ["evaluation frameworks for ranking systems", "evaluation frameworks", "ranking systems", "ndcg", "mrr", "map", "ranking evaluation", "evaluation metrics"]
    }
    
    sample_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/data/sample_candidates.json")
    with open(sample_path, "r", encoding="utf-8") as f:
        candidates = json.load(f)
        
    for cand in candidates:
        cid = cand["candidate_id"]
        
        # Build full text
        profile = cand.get("profile") or {}
        summary = profile.get("summary") or ""
        headline = profile.get("headline") or ""
        career_history = cand.get("career_history") or []
        descriptions = [job.get("description") or "" for job in career_history]
        full_text = f"{headline}. {summary}. " + " ".join(descriptions)
        full_text_lower = full_text.lower()
        
        skills = cand.get("skills", [])
        
        matches = {}
        # Check in skills
        for s in skills:
            name = s.get("name") if isinstance(s, dict) else str(s)
            name_lower = name.lower().strip()
            for cat, keywords in must_have_categories.items():
                if name_lower in keywords or any(k == name_lower for k in keywords):
                    if cat not in matches:
                        matches[cat] = []
                    matches[cat].append(f"Skill:{name}")
                    
        # Check in text for remaining categories
        for cat, keywords in must_have_categories.items():
            if cat not in matches:
                # Search for keywords as whole words or exact terms in text
                for kw in keywords:
                    if kw in full_text_lower:
                        if cat not in matches:
                            matches[cat] = []
                        matches[cat].append(f"Text:{kw}")
                        break
                    
        print(f"Candidate {cid} (Skills count: {len(skills)}):")
        print(f"  Matches: {matches}")
        print(f"  Count: {len(matches)}/5")

if __name__ == "__main__":
    main()
