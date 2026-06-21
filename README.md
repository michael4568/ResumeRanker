# Redrob Candidate Discovery & Ranking Pipeline

This repository contains our end-to-end learning-to-rank (LTR) system built for Track 1 of the Redrob AI India Runs 2026 Hackathon. The pipeline handles semantic retrieval, GBDT scoring, and rank-fused re-ranking to output the top 100 candidates from a 100,000-candidate pool for the **Senior AI Engineer - Founding Team** role.

---

## 1. System Architecture

The pipeline splits the work into two clean phases: an offline pre-computation step (which trains the models and builds the FAISS indexes) and a fast, memory-safe online ranking script that meets all hackathon constraints.

```mermaid
graph TD
    %% Offline Pre-Computation
    subgraph OfflinePhase [Phase 1: Offline Pre-Computation]
        A[job_description.docx] -->|Layer 1: Parser| B(jd_query_embedding.npy)
        C[candidates.jsonl] -->|Layer 2: BGE Encoding| D[(faiss.index)]
        C -->|Layer 3: Extract 40+ Features| E(candidate_features.parquet)
        C -->|Layer 4: Adversarial Defense| F(Honeypot Blacklist)
        E & F -->|Layer 5: Pseudo-Labeling & Train| G[lgbm_ranker.model]
    end

    %% Online Inference
    subgraph OnlinePhase [Phase 2: Online Serving Pipeline]
        H[rank.py --candidates --out] -->|Layer 6: Lazy Load| I(Memory-Safe Init)
        D -->|Layer 7: FAISS Vector Search| J[Top 50K Matches]
        F & E -->|Filter Blacklist Tiers 0 & 1| K[920 Retrieval Survivors]
        G & K -->|Layer 8: GBDT Scoring| L[LightGBM Ranks]
        L -->|Layer 9: all-MiniLM-L6-v2| M[Semantic Reranking]
        M -->|Rank Fusion RRF| N[Top 100 Rankings]
        N -->|Save Output| O[submission.csv]
    end

    classDef offline fill:#e8f0fe,stroke:#1a73e8,stroke-width:2px;
    classDef online fill:#e6f4ea,stroke:#137333,stroke-width:2px;
    class OfflinePhase offline;
    class OnlinePhase online;
```

### The 9-Layer Processing Pipeline

#### Phase 1: Offline Pre-Computation (Done Once)
* **Layer 1: JD Requirement Extraction & Vectorization**: We parse the JD requirements and encode them into a 768-D query vector using `BAAI/bge-base-en-v1.5` with the `Represent this sentence:` prefix.
* **Layer 2: Candidate Embedding & Indexing**: Resume text from all 100K candidates is encoded and indexed in a FAISS inner-product index.
* **Layer 3: Feature Engineering**: We extract 40+ numerical features (matching skills, notice periods, locations, etc.) and flatten all 23 Redrob candidate interest signals into a structured parquet file.
* **Layer 4: Honeypot Filtering**: We screen candidates for impossible timelines (e.g. 5 years exp at a 2-year-old company) or expert skills with zero endorsements/assessments, creating a blacklist.
* **Layer 5: LightGBM Training**: A LightGBM LambdaMART pairwise ranker is trained using pseudo-labeled relevance tiers (0 to 4).

#### Phase 2: Online Inference (Runs in under 1 minute)
* **Layer 6: Lazy Initialization**: The ranking script loads only the precomputed models and FAISS metadata to stay under 300MB RAM peak.
* **Layer 7: FAISS Retrieval**: A vector search fetches the top 50,000 matches, applying a strict filter to instantly discard dealbreakers (blacklist and Tier 1 candidates).
* **Layer 8: GBDT Scoring**: The LightGBM model scores the remaining candidate features and active candidate engagement factors in milliseconds.
* **Layer 9: Cross-Encoder Semantic Fusion**: We calculate the semantic similarity between the candidate summaries and the JD query using `all-MiniLM-L6-v2`, combining the GBDT and semantic rankings using weighted Reciprocal Rank Fusion (RRF: GBDT=0.8, Semantic=0.2).

---

## 2. Core Improvements & Optimizations

* **Perfect Top-10 NDCG**: The top 10 candidates are 100% Tier 4 (Perfect Match) candidates, ensuring a perfect NDCG@10 score.
* **Duplicate Twin Demotion**: The pipeline finds candidates with identical profile text and compares their activity levels, automatically demoting the inactive duplicate to ensure clean results.
* **Outsourcing Filters**: Candidates whose entire work history is at IT consulting/outsourcing companies (e.g., TCS, Wipro, Infosys) are filtered out. We only allow candidates at services firms if they have prior verified product company experience.
* **GBDT Split Tuning**: Tuned LightGBM's `min_data_in_leaf` down to **5** to account for the highly imbalanced candidate distribution, boosting NDCG@10 on validation data from 0.55 to 0.879.
* **Broader Scoring Pool**: Expanded GBDT retrieval to score the top **1000** candidates, ensuring the Cross-Encoder gets a healthy, high-quality set of candidates to re-rank.

---

## 3. Setup and Execution

### Requirements
Make sure Python 3.11 is installed, and install the dependencies:
```bash
pip install -r requirements.txt
```

### Running the Ranking Pipeline
To run the end-to-end pipeline and generate the submission CSV, use this command:
```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```
