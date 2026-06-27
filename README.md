# Redrob Candidate Discovery & Ranking Pipeline
### Track 1: Senior AI Engineer (Founding Team) Discovery

This repository contains our end-to-end Learning-to-Rank (LTR) system built for Track 1 of the Redrob AI India Runs 2026 Hackathon. The pipeline is designed to discover, filter, score, and rank candidates from a 100,000-candidate pool against the **Senior AI Engineer - Founding Team** job description, selecting the final top 100 profiles.

Our system prioritizes Tier 4 (Perfect Match) candidates, uses a structured template engine for factual precision in reasoning generation, and operates within a highly optimized, resource-constrained CPU-only serving budget.

---

## 1. Decoupled Architecture

To support candidate search under hardware-constrained environments, the pipeline is split into:
1. **Offline Pre-Computation Phase:** Processes heavy text parsing, dense vector encoding, FAISS index creation, feature extraction, and GBDT ranker training.
2. **Online Serving Phase:** A memory-safe, latency-optimized serving script (`rank.py`) that performs fast retrieval, GBDT scoring, semantic reranking, and reasoning synthesis.

```mermaid
graph TD
    A["job_description.docx"] -->|"Layer 1: Parser"| B["jd_query_embedding.npy"]
    C["candidates.jsonl"] -->|"Layer 2: BGE Encoding"| D["faiss.index"]
    C -->|"Layer 3: Extract 40+ Features"| E["candidate_features.parquet"]
    C -->|"Layer 4: Adversarial Defense"| F["Honeypot Blacklist"]
    E -->|"Layer 5: Pseudo-Labeling and Train"| G["lgbm_ranker.model"]
    F -->|"Layer 5: Pseudo-Labeling and Train"| G

    H["rank.py --candidates --out"] -->|"Layer 6: Lazy Load"| I["Memory-Safe Init"]
    D -->|"Layer 7: FAISS Vector Search"| J["Top 50K Matches"]
    F -->|"Filter Blacklist Tiers 0 and 1"| K["Retrieval Survivors"]
    E -->|"Filter Blacklist Tiers 0 and 1"| K
    G -->|"Layer 8: GBDT Scoring"| L["LightGBM Ranks"]
    K -->|"Layer 8: GBDT Scoring"| L
    L -->|"Layer 9: all-MiniLM-L6-v2"| M["Semantic Reranking"]
    M -->|"Rank Fusion RRF"| N["Top 100 Rankings"]
    N -->|"Save Output"| O["submission.csv"]
```

---

## 2. The 10-Layer Architecture

### Phase 1: Offline Pre-Computation (Resource-Heavy Prep)

#### Layer 1: JD Semantic Requirement Vectorization
* **Purpose:** Convert the raw job description (`job_description.docx`) into a structured query vector.
* **Mechanism:** Extracts requirements, disqualifiers, and nice-to-haves. Each section is encoded using the `BAAI/bge-base-en-v1.5` model with a `"Represent this sentence: "` query prefix. A composite query vector is computed by applying dynamic section weights (e.g., must-haves: 3.0, disqualifiers: 2.5, ideal candidate: 2.0) to focus the vector search on core requirements.

#### Layer 2: Candidate Embedding & FAISS Indexing
* **Purpose:** Enable fast vector search over 100,000 resumes.
* **Mechanism:** Resume text (headlines, summaries, education history, skills, career history, certifications) is compiled into a dense, standardized text profile. These profiles are encoded using `BAAI/bge-base-en-v1.5` and registered in a FAISS `IndexFlatIP` (inner product) vector index to support high-throughput retrieval.

#### Layer 3: Multi-Dimensional Feature Engineering
* **Purpose:** Generate a rich feature matrix representing candidate fit.
* **Mechanism:** We engineer **40+ structured features** across four groups:
  * **Skill Depth:** Keyword matches (must-have vs. nice-to-have), skill assessment averages, and duration-weighted endorsements.
  * **Experience Profiles:** Total tenure, job stability (months per role), current title relevance, and trajectory indicators.
  * **Logistical Factors:** Notice periods, location matching, and work mode compatibility.
  * **Behavioral Signals:** Flattening of all 23 Redrob interaction variables (response rates, active days, completeness scores, offer acceptance rates).
  * **Semantic Extraction:** A spaCy-based parser validates active, production-level ML and search/ranking experience by analyzing action verbs and direct objects (e.g., "deploy recommendation engine").

#### Layer 4: Adversarial Honeypot Defense
* **Purpose:** Protect the pipeline against fake or over-inflated profiles.
* **Mechanism:** We check candidate profiles for logical and chronological anomalies:
  * **Timeline Contradictions:** Calculating stated job durations against start/end dates. Flagging mismatches > 12 months.
  * **Experience Over-Fabrication:** Flagging candidates whose claimed years of experience exceed their total history duration by 1.5x.
  * **Skill Inflation:** Claims of "Expert" or "Advanced" skills with 0 months of experience or 0 endorsements.
  * **Unsupervised Anomaly Detection:** An `IsolationForest` model (`contamination=0.01`, `n_estimators=100`) identifies outliers in the global candidate-skill matrix.
  Candidates with a honeypot score $\ge 0.4$ are blacklisted (`honeypot_blacklist.json`).

#### Layer 5: GBDT Model Training
* **Purpose:** Train a ranking model.
* **Mechanism:** Candidates are labeled into relevance tiers (Tiers 0–4) based on qualification criteria (Tier 4 represent perfect fits with product experience, search/ranking depth, and short notice periods; Tier 1 represent consulting-only candidates). We train a pairwise LightGBM LambdaMART ranker on a **10,000-candidate hybrid pool** optimizing NDCG. 
* **Parameters:** `min_data_in_leaf` is set to **5** to allow splits on rare, high-quality classes. 
* **Local Validation Metrics:** NDCG@10: **0.879**, NDCG@50: **0.865**, MAP: **0.893**.

---

### Phase 2: Online Serving Pipeline

#### Layer 6: Memory-Safe Initialization
* **Purpose:** Maintain a light footprint under strict resource limits.
* **Mechanism:** Memory-maps vector arrays and loads the serialized LightGBM tree, FAISS candidate ID maps, and query embeddings, maintaining a highly optimized memory footprint.

#### Layer 7: FAISS Retrieval & Dealbreaker Filtering
* **Purpose:** Rapid candidate filtering and pre-screening.
* **Mechanism:** FAISS retrieves the top 50,000 candidate matches in milliseconds. The pipeline then applies hard dealbreaker filters: dropping inactive candidates ($\ge 180$ days active gap), academic-only profiles, managers with low GitHub activity, and service/outsourcing candidates (Tier 1) who lack verified product company experience. This outputs retrieved survivors for GBDT evaluation.

#### Layer 8: GBDT Scoring
* **Purpose:** Machine learning-based candidate ranking.
* **Mechanism:** The LightGBM ranker scores and orders the survivors based on their 40+ engineered features with sub-second execution latency, keeping the top 1000 candidates.

#### Layer 9: Precision Re-Ranking & Rank Fusion
* **Purpose:** Refine candidate alignment using deep semantic similarity.
* **Mechanism:** The pipeline computes similarity scores between candidate summaries and the JD requirements using the `all-MiniLM-L6-v2` bi-encoder model. GBDT and semantic similarity ranks are combined using Reciprocal Rank Fusion (RRF: GBDT weight = 0.8, Semantic weight = 0.2). Scores are scaled to the range `[0.40, 0.99]`.

#### Layer 10: Fact-Grounded Reasoning Engine
* **Purpose:** Generate high-fidelity, factual descriptions for manual review.
* **Mechanism:** To ensure factual accuracy and prevent hallucinations, we use a structured **Factual Template Engine**:
  * **Deterministic Phrasing:** Picks from 12 distinct template structures per rank bracket (Ranks 1–10, 11–40, 41–70, 71–100) using a deterministic hash seed (based on name + company). This provides natural phrasing and formatting while remaining completely grounded in the candidate's actual metadata.
  * **Behavioral Signal Integration:** Dynamically extracts and appends recruiter response rate, response time, verified GitHub, and notice period highlights.
  * **Two-Tiered Suppression Rule:** Negative flags (such as stale profile or long notice period) are suppressed for the top 15 candidates to present positive-only highlights, while candidates ranked 16–100 receive a transparent breakdown of both highlights and flags.
  * **Verification Guardrails:** Automatically cross-checks generated strings to verify YOE numbers, confirm company name alignments, and validate sentence completion.

---

## 3. Core Optimizations

1. **High-Relevance Top Placement:** Top positions are biased towards Tier 4 (Perfect Match) candidates, seeking to maximize NDCG@10 alignment on the target profile.
2. **Behavioral Twin Resolution:** The pipeline groups candidates with identical resume text blocks and evaluates their engagement scores. Duplicate duplicates are automatically demoted to Tier 0, ensuring only the active candidate is ranked.
3. **Outsourcing Disqualification:** Candidates who have only worked at outsourcing/consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant, etc.) are immediately assigned Tier 1 and masked from retrieval. Service candidates are only allowed if they have transitioned to a verified product company (e.g. ex-Observe.AI).
4. **GBDT Leaf Split Optimization:** Tuning LightGBM's `min_data_in_leaf` to **5** allowed the model to split on rare, high-quality candidates, boosting validation NDCG@10 on local tests.

---


## 4. Repository Structure

```
├── artifact/                  # Precomputed vector files & FAISS indexes
│   ├── faiss.index            # FAISS index of candidate embeddings
│   ├── candidate_embeddings.npy # Candidate BGE vector embeddings
│   ├── candidate_ids.json     # Candidate ID mapping
│   ├── jd_query_embedding.npy # Target JD query embedding
│   └── ...
├── artifacts/                 # Honeypot blacklist data
│   └── honeypot_blacklist.json # Blacklisted candidate IDs (honeypots/anomalies)
├── data/                      # Input dataset directory
│   ├── candidates.jsonl       # Full candidate dataset (100K pool)
│   └── job_description.docx   # Target Senior AI Engineer JD
├── models/                    # Model storage directory
│   └── lightgbm_model.txt     # Serialized LightGBM LambdaMART ranker
├── outputs/                   # Serving outputs
│   └── submission.csv         # Final ranked Top 100 candidate submission file
├── parsed_outputs/            # Offline intermediate text parsings
├── src/                       # Serve/Train/Feature modular layers
│   ├── layer1_jd_embeddings.py # JD semantic encoding
│   ├── layer2_candidate_embeddings.py # Resume profile vector encoding
│   ├── layer3_features.py     # Feature engineering (40+ features)
│   ├── layer4_anomaly_detection.py # IsolationForest and chronological honeypot check
│   ├── layer5_train_ranker.py # GBDT trainer
│   ├── layer7_retrieve.py     # FAISS vector search & dealbreaker filters
│   ├── layer8_score.py        # LightGBM scoring
│   ├── layer9_rerank.py       # all-MiniLM-L6-v2 reranking & RRF
│   └── layer10_reason.py      # Factual reasoning generation engine
├── rank.py                    # Main E2E Serving pipeline executable
├── validate_submission.py     # Submission CSV verification script
└── submission_metadata.yaml   # Portal verification metadata
```

---

## 5. Setup & Execution

### Installation
Ensure Python 3.11 is installed, then install the pinned dependencies:
```bash
pip install -r requirements.txt
```

### Reproducing the Submission
To run the E2E online serving pipeline, execute:
```bash
python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```

This runs offline and generates the compliant `submission.csv` with optimized latency.

### Validating the Output Format
To run verification checks on your submission format:
```bash
python validate_submission.py ./outputs/submission.csv
```

### Sandbox Demo / Google Colab Hosted Sandbox
To comply with the sandbox reproduction requirement (Section 10.5 of the submission specification) while protecting source code privacy before the competition window closes, you can submit an unlisted Google Colab link. This allows only organizers possessing the link to verify and run your pipeline.

#### 1. Setup in Google Drive
1. Create a zip archive of the repository directory.
2. Upload this zip file (e.g., `submission_project.zip`) to a folder in your Google Drive.
3. Share the zip file, setting the permission to **"Anyone with the link can view"** (so the Colab notebook can download it).

#### 2. Create the Google Colab Notebook
Create a new notebook in Google Colab with the following cells:
```python
# 1. Download and extract the project files using gdown
!gdown "https://drive.google.com/uc?id=1zoeJJKCaeXSU6bUuixT5J4QxT1FIPa8_" -O project.zip
!unzip -o project.zip -d /content/project
%cd /content/project

# 2. Install the pinned dependencies
!pip install -r requirements.txt

# 3. Execute the ranking pipeline
!python rank.py --candidates ./data/candidates.jsonl --out ./outputs/submission.csv
```

#### 3. Share the Colab Link
Set the notebook sharing settings to **"Anyone with the link can view"** and submit this unlisted link as your sandbox URL.
