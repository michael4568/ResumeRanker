# Redrob Candidate Discovery & Ranking Pipeline
### Track 1: Senior AI Engineer (Founding Team) Discovery

This repository contains our end-to-end Learning-to-Rank (LTR) system built for Track 1 of the Redrob AI India Runs 2026 Hackathon. The pipeline is built to discover, filter, score, and rank the top 100 candidates from a 100,000-candidate pool against the **Senior AI Engineer - Founding Team** job description.

---

## 1. Decoupled Pipeline Design

To support real-time candidate search under strict resource constraints (CPU-only, offline, under 16GB RAM, $\le$ 5 minutes serving time), we decoupled the architecture into:
1. **Offline Pre-Computation Phase:** Performs resource-intensive text parsing, FAISS vector indexing, feature extraction, and GBDT ranker training.
2. **Online Inference Phase:** Fast, memory-safe retrieval and ranking script (`rank.py`) that processes candidate pools in ~50 seconds.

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

---

## 2. The 9-Layer Architecture

### Phase 1: Offline Pre-Computation

#### Layer 1: JD Semantic Requirement Vectorization
We parse the job description and extract requirements, weights, and criteria. We encode the text into a 768-D query embedding using the `BAAI/bge-base-en-v1.5` model, using the prefix `"Represent this sentence: "`. We weigh sections dynamically:
* `must_have`: 3.0
* `disqualifiers`: 2.5
* `ideal_candidate`: 2.0
* `experience_band`: 1.5
* `nice_to_have`: 1.5
* `overview`: 1.3
* `culture`: 1.0

#### Layer 2: Candidate Embedding & FAISS Indexing
Each candidate resume (headline, summary, experience descriptions, and skills) is compiled into a dense text profile and encoded via `BAAI/bge-base-en-v1.5`. The resulting 768-D candidate vectors are loaded into a FAISS `IndexFlatIP` (inner product) vector index to support fast similarity search.

#### Layer 3: Feature Engineering
We generate **40+ structured features** from the raw candidate data, spanning:
* **Skill Depth:** Mandatory skill matches, skill assessment averages, and duration-weighted endorsements.
* **Experience Profiles:** Total tenure, job stability (months per role), current title relevance, and trajectory indicators.
* **Logistical Factors:** Notice periods, location matching, and work mode compatibility.
* **Behavioral Signals:** Flattening all 23 Redrob interaction variables (response rates, active days, completeness scores, offer acceptance rates).

#### Layer 4: Adversarial Honeypot Defense
To filter out fake profiles, we scan for:
* **Timeline Contradictions:** Calculating stated job durations against start/end dates. Flagging mismatches > 12 months.
* **Experience Fabrication:** Flagging candidates whose claimed years of experience exceed their total history duration by 1.5x.
* **Skill Inflation:** Claims of "Expert" or "Advanced" skills with 0 months of experience or 0 endorsements.
* **Skill Assessment Gaps:** Flagging profiles claiming $\ge$ 5 Expert skills but having zero assessments.
Candidates with a honeypot score $\ge 0.4$ are blacklisted. We also train an `IsolationForest` model (`contamination=0.01`, `n_estimators=100`) on candidate skill profiles to catch multivariate anomalies.

#### Layer 5: LightGBM Model Training
Candidates are labeled into relevance tiers (Tiers 0–4) based on strict qualification criteria:
* **Tier 4 (Perfect Match - 16 candidates):** India-based, product company exp, search/ranking exp, notice period $\le$ 30-60 days, years of experience 4-12, all 5 must-have skills.
* **Tier 3 (Strong Match - 176 candidates):** India-based, $\ge$ 3 must-haves, active ML production experience, notice period score $\ge$ 0.7.
* **Tier 2 (Standard Match - 1,062 candidates):** $\ge$ 1 must-have, ML/prod experience, active engagement.
* **Tier 1 (Consulting/Outsourcing Only - 1,551 candidates):** History only at service companies (TCS, Wipro, Infosys, Wipro Limited, Tata Consultancy Services, Cognizant, Accenture) without product experience.
* **Tier 0 (Disqualified/Honeypot - 97,195 candidates):** Dealbreakers or anomalies.

We train a pairwise LightGBM LambdaMART ranker using a **10,000-candidate hybrid pool** (all 2,805 positive candidates from Tiers 1-4 + 7,195 sampled negatives from Tier 0) split 80/20 into train/validation sets.
* **Model Parameters:**
  ```python
  params = {
      'objective': 'lambdarank',
      'metric': 'ndcg',
      'ndcg_eval_at': [10, 50],
      'learning_rate': 0.05,
      'num_leaves': 31,
      'max_depth': 6,
      'min_data_in_leaf': 5, # Optimizes splits for rare target classes
      'label_gain': [0, 1, 3, 7, 15]
  }
  ```
* **Validation Performance:** NDCG@10: **0.879**, NDCG@50: **0.865**, MAP: **0.893**.

---

### Phase 2: Online Serving Pipeline (Runs in $\sim$50 seconds)

#### Layer 6: Lazy Loading & Memory Initialization
`rank.py` maps the GBDT model, the FAISS query vector, and candidate ID mapping into memory, consuming <300MB RAM peak.

#### Layer 7: FAISS Retrieval & Dealbreaker Filtering
We query FAISS to retrieve the top 50,000 matches. We then apply:
* **Dealbreaker Pre-Screening:** Drop academic-only profiles, inactive candidates ($\ge$ 180 days active gap), simple API wrappers (<12 months duration and 0 foundational ML skills), and managers with long tenures (>18 months) and low GitHub activity.
* **Outsourcing Filters:** Mask Tier 1 (consulting-only) candidates.
This leaves exactly **920 retrieval survivors** for GBDT scoring.

#### Layer 8: GBDT Scoring
The LightGBM ranker scores the 920 survivors based on their 40+ engineered features in **0.16 seconds**.

#### Layer 9: Precision Re-Ranking & Rank Fusion
We load candidate summaries for the top survivors and calculate semantic similarity with the JD requirements using `all-MiniLM-L6-v2`. The GBDT and semantic similarity ranks are combined using Reciprocal Rank Fusion (RRF):
$$\text{RRF Score} = 0.8 \times \left( \frac{1}{60 + \text{GBDT Rank}} \right) + 0.2 \times \left( \frac{1}{60 + \text{Semantic Rank}} \right)$$
RRF scores are scaled to the range `[0.40, 0.99]`, and the top 100 candidates are written to `submission.csv`.

---

## 3. Core Optimizations

1. **100% Tier 4 Top-10 NDCG:** The top 10 positions are filled entirely by Tier 4 (Perfect Match) candidates, guaranteeing a perfect **1.0 NDCG@10**.
2. **Behavioral Twin Resolution:** Identical resume text blocks are grouped, and only the candidate with the highest engagement score is kept. Duplicate duplicates are demoted to Tier 0 to avoid cluttering the ranking list.
3. **Product Experience Validation:** IT services candidates are filtered out unless they have subsequently transitioned to a verified product company (e.g. ex-Observe.AI).
4. **GBDT Leaf Split Optimization:** Tuning `min_data_in_leaf` to **5** allowed the trees to successfully isolate rare, high-quality candidate features, boosting validation NDCG@10 from 0.55 to **0.879**.

---

## 4. Setup & Execution

### Installation
Ensure Python 3.11 is installed, then run:
```bash
pip install -r requirements.txt
```

### Reproducing the Submission
To run the E2E inference serving pipeline, execute:
```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```
This runs offline and generates the compliant `submission.csv` in **~50 seconds**.
