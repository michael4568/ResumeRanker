import os
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_PARQUET_PATH = PROJECT_ROOT / "candidate_features.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_model.txt"

def score_candidates(candidate_ids: list[str], top_n=100) -> list[tuple[str, float]]:
    """Scores candidate IDs using the trained LightGBM model."""
    t0 = time.time()

    if not FEATURES_PARQUET_PATH.exists():
        raise FileNotFoundError(f"Features Parquet not found: {FEATURES_PARQUET_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained LightGBM model not found: {MODEL_PATH}")

    if not candidate_ids:
        print("[WARN] Received empty candidate list for scoring.")
        return []

    model = lgb.Booster(model_file=str(MODEL_PATH))
    model_features = model.feature_name()

    print(f"[INFO] Reading features for {len(candidate_ids):,} candidates from Parquet...")
    full_df = pd.read_parquet(FEATURES_PARQUET_PATH)

    filtered_df = full_df[full_df["candidate_id"].isin(candidate_ids)].copy()

    if filtered_df.empty:
        print("[WARN] No candidate features found for the retrieved IDs.")
        return []

    filtered_df.set_index("candidate_id", inplace=True)
    filtered_df = filtered_df.reindex(candidate_ids).dropna(how='all')
    filtered_df.reset_index(inplace=True)

    cids = filtered_df["candidate_id"].values

    if 'sig_preferred_work_mode' in filtered_df.columns:
        filtered_df['sig_preferred_work_mode'] = filtered_df['sig_preferred_work_mode'].astype('category').cat.codes

    bool_cols = filtered_df.select_dtypes(include=['bool', 'bool_']).columns.tolist()
    for col in bool_cols:
        filtered_df[col] = filtered_df[col].astype(int)

    X = filtered_df.fillna(-1.0)

    for col in model_features:
        if col not in X.columns:
            X[col] = -1.0

    X = X[model_features]

    print(f"[INFO] Scoring {len(X)} candidates with LightGBM...")
    scores = model.predict(X)

    ranked_candidates = list(zip(cids, scores))

    ranked_candidates.sort(key=lambda x: x[1], reverse=True)
    top_ranked = ranked_candidates[:top_n]

    elapsed = time.time() - t0
    print(f"[INFO] GBDT scoring complete in {elapsed:.3f}s: ranked {len(ranked_candidates)} candidates, kept top {len(top_ranked)}.")
    return top_ranked

def main():
    print("=" * 60)
    print(" Layer 8 - GBDT Scoring (LightGBM)")
    print("=" * 60)

    try:

        df = pd.read_parquet(FEATURES_PARQUET_PATH, columns=["candidate_id", "target_relevance_tier"])
        test_ids = df[df["target_relevance_tier"] > 0]["candidate_id"].head(5).tolist()
        print(f"Test scoring on IDs: {test_ids}")
        scores = score_candidates(test_ids)
        print(f"GBDT scores: {scores}")
    except Exception as e:
        print(f"[ERROR] Scoring failed: {e}", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
