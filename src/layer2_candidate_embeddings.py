"""
Layer 2 – Candidate Embeddings & FAISS Index
=============================================
Reads raw candidates from data/candidates.jsonl, extracts rich textual profiles
using a highly granular schema (including headlines, summaries, current company/title/industry,
years of experience, location, preferred work mode, willing to relocate, languages,
full career history with descriptions and durations, education with grade and tier,
skills with proficiency and durations, certifications, and logistical signals),
encodes them using BAAI/bge-base-en-v1.5 (WITHOUT the query prefix), and builds
an inner-product FAISS index for exact cosine similarity retrieval.

Outputs (in artifact/):
  - candidate_ids.json       : Maps FAISS row index ↔ CAND_XXXXXXX ID
  - candidate_embeddings.npy : (N_candidates, 768) matrix
  - faiss.index              : Highly optimized vector search index
"""

import os
# Disable TensorFlow to avoid compatibility conflicts
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import time
from pathlib import Path
import numpy as np
import faiss
import torch

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_CANDIDATES_PATH = PROJECT_ROOT / "data" / "candidates.jsonl"
OUTPUT_DIR = PROJECT_ROOT / "artifact"

ID_MAP_PATH = OUTPUT_DIR / "candidate_ids.json"
EMB_OUT_PATH = OUTPUT_DIR / "candidate_embeddings.npy"
FAISS_INDEX_PATH = OUTPUT_DIR / "faiss.index"

# ---------------------------------------------------------------------------
# Model Config
# ---------------------------------------------------------------------------
MODEL_NAME = "BAAI/bge-base-en-v1.5"
EMBEDDING_DIM = 768
BATCH_SIZE = 128  # Adjust based on system capacity (safe for memory)

def format_candidate_text(cand: dict) -> str:
    """
    Construct a dense, rich text representation for a candidate.
    Extracts profile summary, headline, location, years of experience, current title,
    current company, industry, languages, preferred work mode, willing to relocate,
    career history details (with descriptions and duration), education (with grade and tier),
    skills (with proficiency and duration), certifications, and key logistical signals.
    """
    profile = cand.get("profile", {})
    headline = profile.get("headline", "")
    summary = profile.get("summary", "")
    location = profile.get("location", "")
    country = profile.get("country", "")
    years_exp = profile.get("years_of_experience")
    curr_title = profile.get("current_title", "")
    curr_comp = profile.get("current_company", "")
    curr_ind = profile.get("current_industry", "")
    
    parts = []
    
    # Headline & Summary
    if headline and isinstance(headline, str):
        parts.append(f"Headline: {headline.strip()}")
    if summary and isinstance(summary, str):
        parts.append(f"Summary: {summary.strip()}")
        
    # Metadata & Details
    meta_info = []
    if curr_title and isinstance(curr_title, str):
        meta_info.append(f"Current Title: {curr_title.strip()}")
    if curr_comp and isinstance(curr_comp, str):
        meta_info.append(f"Current Company: {curr_comp.strip()}")
    if curr_ind and isinstance(curr_ind, str):
        meta_info.append(f"Industry: {curr_ind.strip()}")
    if years_exp is not None:
        meta_info.append(f"Years of Experience: {years_exp}")
        
    loc_str = ""
    if location and country:
        loc_str = f"{location.strip()}, {country.strip()}"
    elif location:
        loc_str = location.strip()
    elif country:
        loc_str = country.strip()
    if loc_str:
        meta_info.append(f"Location: {loc_str}")
        
    # Preferences & Logistical Signals
    signals = cand.get("redrob_signals", {})
    work_mode = signals.get("preferred_work_mode")
    relocate = signals.get("willing_to_relocate")
    open_to_work = signals.get("open_to_work_flag")
    notice_period = signals.get("notice_period_days")
    salary = signals.get("expected_salary_range_inr_lpa", {})
    
    if work_mode and isinstance(work_mode, str):
        meta_info.append(f"Preferred Work Mode: {work_mode.strip()}")
    if relocate is not None:
        rel_str = "Yes" if relocate else "No"
        meta_info.append(f"Willing to Relocate: {rel_str}")
    if open_to_work is not None:
        open_str = "Yes" if open_to_work else "No"
        meta_info.append(f"Open to Work: {open_str}")
    if notice_period is not None:
        meta_info.append(f"Notice Period: {notice_period} days")
        
    if isinstance(salary, dict) and ('min' in salary or 'max' in salary):
        sal_min = salary.get('min', '')
        sal_max = salary.get('max', '')
        sal_str = f"{sal_min}-{sal_max} LPA INR".strip("- ")
        if sal_str:
            meta_info.append(f"Expected Salary: {sal_str}")
            
    # Languages
    langs = cand.get("languages", [])
    if langs and isinstance(langs, list):
        lang_parts = []
        for l in langs:
            if not isinstance(l, dict): continue
            lang_name = l.get("language")
            prof = l.get("proficiency")
            if lang_name:
                if prof:
                    lang_parts.append(f"{lang_name} ({prof})")
                else:
                    lang_parts.append(lang_name)
        if lang_parts:
            meta_info.append(f"Languages: {', '.join(lang_parts)}")
            
    if meta_info:
        parts.append("Profile Info: " + " | ".join(meta_info))
        
    # Career History (with Descriptions and Durations)
    career_history = cand.get("career_history", [])
    if career_history and isinstance(career_history, list):
        career_parts = []
        for h in career_history:
            if not isinstance(h, dict): continue
            title = h.get("title", "")
            company = h.get("company", "")
            description = h.get("description", "")
            duration_months = h.get("duration_months")
            
            job_str = ""
            if title and company:
                job_str = f"{title} at {company}"
            elif title:
                job_str = title
            elif company:
                job_str = company
                
            if job_str:
                if duration_months is not None:
                    job_str += f" ({duration_months} months)"
                if description and isinstance(description, str):
                    job_str += f": {description.strip()}"
                career_parts.append(job_str)
                
        if career_parts:
            parts.append("Experience: " + " | ".join(career_parts))
            
    # Education (with Grade and Tier)
    education = cand.get("education", [])
    if education and isinstance(education, list):
        edu_parts = []
        for e in education:
            if not isinstance(e, dict): continue
            degree = e.get("degree", "")
            field = e.get("field_of_study", "")
            inst = e.get("institution", "")
            grade = e.get("grade", "")
            tier = e.get("tier", "")
            
            edu_str_parts = []
            if degree:
                edu_str_parts.append(degree)
            if field:
                edu_str_parts.append(f"in {field}")
            if inst:
                edu_str_parts.append(f"from {inst}")
                
            base_edu = " ".join(edu_str_parts)
            
            qualifiers = []
            if grade: qualifiers.append(str(grade))
            if tier: qualifiers.append(str(tier))
            
            if qualifiers:
                base_edu += f" ({', '.join(qualifiers)})"
                
            if base_edu.strip():
                edu_parts.append(base_edu.strip())
                
        if edu_parts:
            parts.append("Education: " + " | ".join(edu_parts))
            
    # Skills (with Proficiency and Duration)
    skills = cand.get("skills", [])
    if skills and isinstance(skills, list):
        skill_names = []
        for s in skills:
            if isinstance(s, dict):
                name = s.get("name")
                if name:
                    name_str = str(name).strip()
                    prof = s.get("proficiency")
                    dur = s.get("duration_months")
                    
                    details = []
                    if prof: details.append(str(prof))
                    if dur is not None: details.append(f"{dur} months")
                    
                    if details:
                        skill_names.append(f"{name_str} ({', '.join(details)})")
                    else:
                        skill_names.append(name_str)
            elif isinstance(s, str):
                skill_names.append(s.strip())
                
        if skill_names:
            parts.append("Skills: " + ", ".join(skill_names))
            
    # Certifications
    certs = cand.get("certifications", [])
    if certs and isinstance(certs, list):
        cert_names = []
        for c in certs:
            if isinstance(c, dict):
                name = c.get("name")
                if name:
                    cert_names.append(str(name).strip())
            elif isinstance(c, str):
                cert_names.append(c.strip())
        if cert_names:
            parts.append("Certifications: " + ", ".join(cert_names))
            
    return " ".join(parts).strip()

def load_candidates(filepath: Path) -> tuple[list[str], list[str]]:
    """
    Stream candidates from JSONL, format them into dense texts,
    and maintain strict ID ordering for FAISS mapping.
    """
    print(f"[INFO] Loading candidates from {filepath} ...")
    candidate_ids = []
    texts = []
    
    t0 = time.time()
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            candidate_ids.append(cand["candidate_id"])
            full_text = format_candidate_text(cand)
            texts.append(full_text)
            
    print(f"[INFO] Loaded {len(candidate_ids)} candidates in {time.time() - t0:.1f}s")
    return candidate_ids, texts

def encode_candidates(model_name: str, texts: list[str]) -> np.ndarray:
    """
    Encode candidate texts into dense 768-D vectors.
    L2 normalization is applied to allow inner-product (cosine) search in FAISS.
    """
    from sentence_transformers import SentenceTransformer
    
    print(f"[INFO] Loading model: {model_name} ...")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    
    model = SentenceTransformer(model_name, device=device)
    
    print(f"[INFO] Encoding {len(texts)} candidates (This will take time) ...")
    t0 = time.time()
    
    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,  # Crucial for FAISS IndexFlatIP (cosine similarity)
    )
    
    elapsed = time.time() - t0
    print(f"[INFO] Encoding complete in {elapsed:.1f}s → shape {embeddings.shape}")
    return embeddings.astype(np.float32)

def build_faiss_index(embeddings: np.ndarray, index_path: Path):
    """
    Build and persist an exact-search FAISS index using Inner Product.
    """
    print(f"[INFO] Building FAISS IndexFlatIP for dimension {EMBEDDING_DIM} ...")
    
    # Inner product on L2-normalized vectors calculates cosine similarity
    index = faiss.IndexFlatIP(EMBEDDING_DIM) 
    index.add(embeddings)
    
    faiss.write_index(index, str(index_path))
    print(f"[SAVE] FAISS index written to {index_path.name}")
    return index

def run_validation_test(index, candidate_ids: list[str]):
    """
    Run a sanity check search using the JD query embedding from Layer 1.
    """
    jd_query_path = OUTPUT_DIR / "jd_query_embedding.npy"
    if not jd_query_path.exists():
        print("[WARN] Layer 1 JD query embedding not found, skipping validation test.")
        return
        
    print("[INFO] Running verification retrieval test ...")
    query_vector = np.load(jd_query_path).astype(np.float32)
    assert query_vector.shape == (1, EMBEDDING_DIM), f"Unexpected query shape: {query_vector.shape}"
    
    # Query FAISS index for top 5 candidates
    k = 5
    distances, indices = index.search(query_vector, k)
    
    print("\n==================================================")
    print(" SANITY SEARCH RESULTS (Top 5 matches for JD)")
    print("==================================================")
    for rank, (idx, dist) in enumerate(zip(indices[0], distances[0]), 1):
        cand_id = candidate_ids[idx]
        print(f"Rank {rank}: ID={cand_id} | Similarity={dist:.4f}")
    print("==================================================\n")

def main():
    print("=" * 60)
    print(" Layer 2 – Candidate Embeddings & Indexing")
    print(f" Model : {MODEL_NAME}")
    print("=" * 60)
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Load and parse candidates
    c_ids, c_texts = load_candidates(RAW_CANDIDATES_PATH)
    
    # 2. Save strict ordering of candidate IDs
    with open(ID_MAP_PATH, "w", encoding="utf-8") as f:
        json.dump(c_ids, f)
    print(f"[SAVE] {ID_MAP_PATH.name}")
    
    # 3. Compute Embeddings
    embeddings = encode_candidates(MODEL_NAME, c_texts)
    
    # 4. Save raw vectors
    np.save(EMB_OUT_PATH, embeddings)
    print(f"[SAVE] {EMB_OUT_PATH.name}")
    
    # 5. Build FAISS vector index
    index = build_faiss_index(embeddings, FAISS_INDEX_PATH)
    
    # 6. Run sanity check search
    run_validation_test(index, c_ids)
    
    print("✓ Candidate indexing complete. Vector space is ready for Layer 3.")

if __name__ == "__main__":
    main()
