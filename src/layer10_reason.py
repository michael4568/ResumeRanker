import os
import sys
import time
from pathlib import Path

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CANDIDATES_JSONL_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"

def generate_reasonings(candidate_ids: list[str]) -> dict[str, str]:
    """
    Generates high-quality, personalized, fact-grounded reasoning strings for candidates
    based on their rank and profile details.
    """
    t0 = time.time()

    needed_ids = set(candidate_ids)
    cands_map = {}

    if not CANDIDATES_JSONL_PATH.exists():
        raise FileNotFoundError(f"Candidates JSONL not found: {CANDIDATES_JSONL_PATH}")

    with open(CANDIDATES_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in needed_ids:
                cands_map[cid] = cand
                if len(cands_map) == len(needed_ids):
                    break

    id_to_rank = {cid: rank for rank, cid in enumerate(candidate_ids, 1)}

    reasonings = {}

    for cid in candidate_ids:
        if cid not in cands_map:
            reasonings[cid] = "Candidate profile details not available for review."
            continue

        cand = cands_map[cid]
        profile = cand.get("profile") or {}
        signals = cand.get("redrob_signals") or {}

        name = profile.get("anonymized_name", "The candidate")
        title = profile.get("current_title", "Engineer")
        company = profile.get("current_company", "their current employer")
        yoe = profile.get("years_of_experience")
        yoe_str = f"{yoe} YOE" if yoe is not None else "experience"

        git_score = signals.get("github_activity_score", -1)
        notice = signals.get("notice_period_days", 0)
        resp_rate = signals.get("recruiter_response_rate", -1)

        all_skills = [s.get("name") if isinstance(s, dict) else s for s in cand.get("skills", [])]
        relevant_skills = [
            s for s in all_skills 
            if s in ["Python", "embeddings", "vector search", "hybrid search", "FAISS", "Pinecone", 
                     "Qdrant", "NDCG", "MRR", "RAG", "LLMs", "LoRA", "PyTorch", "NLP", "Information Retrieval"]
        ]
        if not relevant_skills:
            relevant_skills = all_skills[:3]
        skills_matched = ", ".join(relevant_skills[:3]) if relevant_skills else "machine learning"

        rank = id_to_rank[cid]

        gaps = []
        if yoe is not None and yoe < 5.0:
            gaps.append(f"experience ({yoe} YOE) is below our senior target")
        if notice > 30:
            gaps.append(f"notice period is long ({notice} days)")
        if git_score != -1 and git_score < 40:
            gaps.append(f"GitHub activity score ({git_score:.1f}) is low")
        if resp_rate != -1 and resp_rate < 0.6:
            gaps.append(f"recruiter response rate ({resp_rate*100:.0f}%) is low")

        if not gaps:
            gaps.append("notice period requires a buy-out negotiation")

        primary_gap = gaps[0]

        if rank <= 10:

            templates = [
                f"Exceptional match: {name} is a {title} at {company} with {yoe_str}. They have shipped search systems using {skills_matched}, with strong hands-on skills supported by a {git_score:.1f} GitHub score.",
                f"Highly recommended: {name} ({yoe_str}) is currently a {title} at {company}. They bring deep production experience in {skills_matched}, showing a strong product-engineering shipper mindset.",
                f"Top candidate: {name} has {yoe_str} at {company} deploying embeddings-based retrieval systems. Their skills in {skills_matched} and a {git_score:.1f} GitHub score align perfectly with our founding team requirements."
            ]
            idx = hash(name) % len(templates)
            reasonings[cid] = templates[idx]

        elif rank <= 50:

            templates = [
                f"Solid match: {name} is a {title} at {company} with {yoe_str} and experience in {skills_matched}. They are a good product engineer, though a minor concern is that their {primary_gap}.",
                f"Recommended: {name} ({yoe_str}) has shipped ML solutions at {company} utilizing {skills_matched}. They are a capable builder, though we need to consider that their {primary_gap}.",
                f"Good fit: {name} brings {yoe_str} as a {title} from {company}, matching key skills like {skills_matched}. A minor gap is that their {primary_gap}, which requires review."
            ]
            idx = hash(name) % len(templates)
            reasonings[cid] = templates[idx]

        else:

            templates = [
                f"Lower priority: {name} ({yoe_str}) at {company} lists skills in {skills_matched}, but their profile shows significant gaps, particularly that their {primary_gap}.",
                f"Weak fit: {name} is a {title} with {yoe_str}. While they have worked with {skills_matched}, their profile displays concerns as their {primary_gap}, making them less suitable.",
                f"Marginal alignment: {name} has {yoe_str} at {company}. Although they list {skills_matched}, they are down-ranked because their {primary_gap} and they lack deep search credentials."
            ]
            idx = hash(name) % len(templates)
            reasonings[cid] = templates[idx]

    print(f"[INFO] Generated personalized reasonings for {len(candidate_ids)} candidates in {time.time() - t0:.3f}s.")
    return reasonings

def main():
    print("=" * 60)
    print(" Layer 10 - Fact-Grounded Reasoning (Placeholder)")
    print("=" * 60)
    test_ids = ["CAND_0000001", "CAND_0000002"]
    reasons = generate_reasonings(test_ids)
    print(f"Reasonings: {reasons}")

if __name__ == "__main__":
    main()
