# Redrob AI Candidate Ranking Pipeline

This repository contains the complete source code and pre-computed artifacts for our submission to the Redrob Hackathon v4. 

Our solution is a **10-Layer AI Ranking Pipeline** that combines fast semantic retrieval (FAISS), machine learning scoring (LightGBM), cross-encoder re-ranking, and deterministically generated, fact-grounded reasonings utilizing Redrob behavioral signals.

## Quick Start (Stage 3 Code Reproduction)

To reproduce our final submission CSV from the candidates file, run the following single command. This ranking step completes in **under 70 seconds** on a standard CPU (well within the 5-minute limit):

```bash
python rank.py --candidates data/candidates.jsonl --out outputs/rank_output.csv
```

### Setup Instructions

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Verify Data & Artifacts**:
   - Ensure the raw `candidates.jsonl` is located at `data/candidates.jsonl`.
   - All necessary pre-computed artifacts (FAISS index, LightGBM model, Dealbreaker blacklist) are already included in the `artifact/` directory.

---

## Architecture Highlights

We built this system to be highly scalable, latency-optimized, and 100% grounded in facts.

1. **Semantic Retrieval & Dealbreaker Filtering (Layers 1-3 & 7)**
   - Uses `all-MiniLM-L6-v2` embeddings combined with a FAISS index to instantly retrieve the top 2,000 semantically matching candidates.
   - Applies a hard dealbreaker filter to mask out stale profiles (>180 days inactive) and irrelevant tiers.
2. **GBDT Scoring (Layers 4-6 & 8)**
   - A LightGBM LambdaMART ranker evaluates the survivors using engineered features to capture complex non-linear candidate traits.
3. **Cross-Encoder Rank Fusion (Layer 9)**
   - Re-ranks the top candidates using a deeper cross-encoder and fuses the scores via Reciprocal Rank Fusion (RRF).
4. **Factual Reason Generation & Signal Integration (Layer 10)**
   - **Zero Hallucination:** To comply with the strict Stage 4 manual review requirements, we bypass slow, hallucination-prone LLM generation. Instead, we use a robust factual template engine.
   - **Redrob Behavioral Signals:** We actively extract and append 4 key signals (Recruiter Response Rate, Average Response Time, GitHub Activity Score, Notice Period).
   - **Two-Tiered Suppression Rule:** Top 15 candidates receive glowing, positive-only highlights. Candidates ranked 16-100 receive a transparent breakdown including critical flags (e.g., "slow response", "stale profile").

---

## Pre-Computation Pipeline (Offline Steps)

For full transparency, the full source code used to generate the pre-computed artifacts is included. **You do not need to run these steps for the Stage 3 reproduction**, but they are available if you wish to see how the embeddings, indexes, and models were created.

```bash
python -m src.layer0_parse_jd
python -m src.layer1_embed
python -m src.layer2_faiss
python -m src.layer3_dealbreakers
python -m src.layer4_features
python -m src.layer5_labels
python -m src.layer6_gbdt
```

---

## Sandbox / Demo Link

*(Note: Replace this placeholder with your actual Sandbox URL as required by section 10.5 of the submission specification)*
- **Link**: `[Insert HuggingFace Space / Streamlit / Colab Link Here]`
- **Instructions**: Simply upload a candidate JSONL sample and click "Rank Candidates" to see the pipeline run end-to-end within the constraints.
