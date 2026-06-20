import os
import sys
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
import faiss
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import ndcg_score

# Paths definition
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_CSV_PATH = PROJECT_ROOT / "candidate_features.csv"
FAISS_INDEX_PATH = PROJECT_ROOT / "artifact" / "faiss.index"
JD_QUERY_EMBEDDING_PATH = PROJECT_ROOT / "artifact" / "jd_query_embedding.npy"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "lightgbm_model.txt"

def compute_ap(y_true, y_pred, threshold=1):
    """Computes Average Precision (AP) for a single query group."""
    y_true_binary = (y_true >= threshold).astype(int)
    if y_true_binary.sum() == 0:
        return 0.0
    sorted_indices = np.argsort(y_pred)[::-1]
    y_true_sorted = y_true_binary[sorted_indices]
    
    hits = 0
    sum_precisions = 0.0
    for k, label in enumerate(y_true_sorted):
        if label == 1:
            hits += 1
            precision_at_k = hits / (k + 1)
            sum_precisions += precision_at_k
    return sum_precisions / y_true_binary.sum()

def main():
    print("=" * 60)
    print(" Layer 5 - LightGBM LambdaMART Training")
    print("=" * 60)

    # 1. Load data & check paths
    if not FEATURES_CSV_PATH.exists():
        print(f"[ERROR] Features CSV not found: {FEATURES_CSV_PATH}", file=sys.stderr)
        sys.exit(1)
    if not FAISS_INDEX_PATH.exists():
        print(f"[ERROR] FAISS index not found: {FAISS_INDEX_PATH}", file=sys.stderr)
        sys.exit(1)
    if not JD_QUERY_EMBEDDING_PATH.exists():
        print(f"[ERROR] JD query embedding not found: {JD_QUERY_EMBEDDING_PATH}", file=sys.stderr)
        sys.exit(1)

    print("[INFO] Loading features, FAISS index, and JD embedding...")
    df = pd.read_csv(FEATURES_CSV_PATH)
    index = faiss.read_index(str(FAISS_INDEX_PATH))
    jd_query_embedding = np.load(JD_QUERY_EMBEDDING_PATH)

    print(f"[INFO] Loaded feature matrix with shape: {df.shape}")
    print(f"[INFO] Loaded FAISS index (total vectors: {index.ntotal}, dimension: {index.d})")
    print(f"[INFO] Loaded JD embedding shape: {jd_query_embedding.shape}")

    # 2. Compute embedding similarity using FAISS
    print("[INFO] Querying FAISS index for candidate similarity search...")
    # Ensure float32 and shape (1, 768)
    query_vector = jd_query_embedding.astype('float32')
    if query_vector.ndim == 1:
        query_vector = np.expand_dims(query_vector, axis=0)
        
    similarities, indices = index.search(query_vector, k=100000)
    
    sorted_indices = indices[0]
    sorted_sims = similarities[0]
    
    print(f"[INFO] Cosine similarity range (FAISS): [{sorted_sims.min():.4f}, {sorted_sims.max():.4f}]")

    # 3. Create Hybrid Pool
    print("[INFO] Building 10,000 hybrid candidate training pool...")
    top_5k_indices = sorted_indices[:5000]
    remaining_indices = sorted_indices[5000:]

    np.random.seed(42)
    random_5k_indices = np.random.choice(remaining_indices, size=5000, replace=False)
    
    hybrid_indices = np.concatenate([top_5k_indices, random_5k_indices])
    
    # Build hybrid df and keep label/ids
    hybrid_df = df.iloc[hybrid_indices].copy()
    print(f"[INFO] Hybrid pool shape: {hybrid_df.shape}")

    # Inspect targets distribution in hybrid pool
    print("\n[INFO] Target Relevance Tier Distribution in Hybrid Pool:")
    tier_counts = hybrid_df["target_relevance_tier"].value_counts().sort_index()
    for tier, count in tier_counts.items():
        pct = (count / len(hybrid_df)) * 100
        print(f"  Tier {tier}: {count:>4} candidates ({pct:5.2f}%)")
    print()

    # 4. Clean Columns & Encode Categoricals
    print("[INFO] Preparing features for training...")
    
    # Save target and candidate_id
    y_hybrid = hybrid_df["target_relevance_tier"].values
    
    # Convert all boolean columns to int
    bool_cols = hybrid_df.select_dtypes(include=['bool', 'bool_']).columns.tolist()
    for col in bool_cols:
        hybrid_df[col] = hybrid_df[col].astype(int)

    # Process categorical column "sig_preferred_work_mode"
    if 'sig_preferred_work_mode' in hybrid_df.columns:
        hybrid_df['sig_preferred_work_mode'] = hybrid_df['sig_preferred_work_mode'].astype('category').cat.codes

    # Identify columns to drop (including candidate_id, target, dates, and similarity if added)
    cols_to_drop = ["candidate_id", "target_relevance_tier", "sig_signup_date", "sig_last_active_date"]
    
    # We must NOT include the raw vector similarity score as a training feature!
    # Let's check if it exists in the df, if so drop it, or ensure we don't add it.
    if "embedding_similarity" in hybrid_df.columns:
        cols_to_drop.append("embedding_similarity")
        
    X_hybrid = hybrid_df.drop(columns=[col for col in cols_to_drop if col in hybrid_df.columns])
    
    # Fill remaining NaNs with -1.0
    X_hybrid = X_hybrid.fillna(-1.0)

    # Sanity check: Ensure all columns are numeric
    non_numeric_cols = X_hybrid.select_dtypes(exclude=[np.number]).columns.tolist()
    if non_numeric_cols:
        print(f"[ERROR] Non-numeric columns remain in features: {non_numeric_cols}", file=sys.stderr)
        sys.exit(1)

    print(f"[INFO] Training feature matrix X shape: {X_hybrid.shape}")

    # 5. Train/Validation Split
    X_train, X_val, y_train, y_val = train_test_split(
        X_hybrid, y_hybrid, test_size=0.2, random_state=42, stratify=y_hybrid
    )
    print(f"[INFO] Train features X_train shape: {X_train.shape}")
    print(f"[INFO] Val features X_val shape: {X_val.shape}")

    # 6. Define Groups and Create LightGBM Dataset
    group_train = [len(X_train)]
    group_val = [len(X_val)]

    train_dataset = lgb.Dataset(X_train, label=y_train, group=group_train)
    val_dataset = lgb.Dataset(X_val, label=y_val, group=group_val, reference=train_dataset)

    # 7. Configure Parameters & Train
    print("[INFO] Training LightGBM LambdaMART ranker...")
    params = {
        'objective': 'lambdarank',
        'metric': 'ndcg',
        'ndcg_eval_at': [10, 50],
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': 6,
        'min_data_in_leaf': 50,
        'label_gain': [0, 1, 3, 7, 15],  # gain for tiers 0, 1, 2, 3, 4
        'verbosity': -1,
        'random_state': 42
    }

    evals_result = {}
    model = lgb.train(
        params,
        train_dataset,
        num_boost_round=500,
        valid_sets=[train_dataset, val_dataset],
        valid_names=['train', 'val'],
        callbacks=[
            lgb.early_stopping(stopping_rounds=30, verbose=True),
            lgb.log_evaluation(period=10),
            lgb.record_evaluation(evals_result)
        ]
    )

    print("[INFO] Model training complete.")

    # 8. Evaluate on Validation Set
    y_pred = model.predict(X_val)
    
    # Reshape for sklearn ndcg_score
    y_true_2d = y_val.reshape(1, -1)
    y_score_2d = y_pred.reshape(1, -1)
    
    val_ndcg_10 = ndcg_score(y_true_2d, y_score_2d, k=10)
    val_ndcg_50 = ndcg_score(y_true_2d, y_score_2d, k=50)
    val_map = compute_ap(y_val, y_pred, threshold=1) # Treat tiers >= 1 as relevant

    print("\n" + "=" * 60)
    print(" Validation Evaluation Results:")
    print("=" * 60)
    print(f" NDCG@10 : {val_ndcg_10:.6f}")
    print(f" NDCG@50 : {val_ndcg_50:.6f}")
    print(f" MAP     : {val_map:.6f}  (relevance >= 1)")
    print("=" * 60 + "\n")

    # 9. Save the serialized model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"[SAVE] Model serialized and saved to: {MODEL_PATH}")
    print(f"[SAVE] Serialized model file size: {MODEL_PATH.stat().st_size:,} bytes")
    print("Done: Layer 5 training complete.")

if __name__ == "__main__":
    main()
