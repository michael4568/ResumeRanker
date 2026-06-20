import pandas as pd
import json
from pathlib import Path

def main():
    csv_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/candidate_features.csv")
    blacklist_path = Path("c:/Users/rasha/OneDrive/Desktop/RedRobHack/artifacts/honeypot_blacklist.json")
    
    print("=" * 60)
    print(" Candidate Features Verification")
    print("=" * 60)
    
    if not csv_path.exists():
        print(f"[ERROR] CSV file not found at: {csv_path}")
        return
        
    print(f"[INFO] Loading CSV file {csv_path.name}...")
    df = pd.read_csv(csv_path)
    print(f"[INFO] Loaded feature matrix: shape={df.shape}")
    
    # 1. Row count validation
    if len(df) == 100000:
        print("[OK] Row Count Validation: SUCCESS (Exactly 100,000 candidates)")
    else:
        print(f"[FAIL] Row Count Validation: Expected 100,000, got {len(df)}")
        
    # 2. NaN values validation
    nan_counts = df.isna().sum()
    total_nans = nan_counts.sum()
    if total_nans == 0:
        print("[OK] NaN Values Validation: SUCCESS (No missing values in the matrix)")
    else:
        print(f"[WARN] NaN Values Found: {total_nans} total NaNs across columns.")
        cols_with_nan = nan_counts[nan_counts > 0]
        for col, count in cols_with_nan.items():
            print(f"   - Column '{col}': {count} missing values")
            
    # 3. Target Relevance distribution
    print("\nTarget Relevance Tier Distribution:")
    dist = df["target_relevance_tier"].value_counts().sort_index()
    for tier, count in dist.items():
        pct = (count / len(df)) * 100
        print(f"  Tier {tier}: {count:>6} candidates ({pct:.2f}%)")
        
    # 4. Verify Blacklist Exclusion
    if blacklist_path.exists():
        with open(blacklist_path, "r") as f:
            blacklist_ids = set(json.load(f))
        
        blacklist_rows = df[df["candidate_id"].isin(blacklist_ids)]
        print(f"\n[INFO] Found {len(blacklist_rows)} blacklisted candidates in the feature matrix.")
        blacklist_tiers = blacklist_rows["target_relevance_tier"].value_counts()
        print("Blacklisted candidates target tiers:")
        for tier, count in blacklist_tiers.items():
            print(f"  Tier {tier}: {count}")
        if len(blacklist_rows) > 0 and (blacklist_rows["target_relevance_tier"] != 0).any():
            print("[FAIL] Blacklist target mapping: Some blacklisted candidates were not assigned Tier 0!")
        else:
            print("[OK] Blacklist Exclusion Validation: SUCCESS (All blacklisted candidates assigned Tier 0)")
            
    # 5. Inspect sample of Tier 4
    tier_4_df = df[df["target_relevance_tier"] == 4]
    print(f"\nTier 4 (Perfect Match) candidates count: {len(tier_4_df)}")
    if len(tier_4_df) > 0:
        print("Sample Tier 4 candidates:")
        for idx, row in tier_4_df.head(3).iterrows():
            print(f" - ID: {row['candidate_id']} | Exp: {row['years_of_experience']}y | Skills Match: {row['must_have_skill_count']}/5")
            print(f"   Product Company Exp: {row['has_product_company_exp']} | India: {row['is_india']}")
            print(f"   Notice Score: {row['notice_period_score']} | Search/Ranking Exp: {row['has_ranking_search_rec_exp']}")
            print(f"   Github Activity: {row['github_activity_score']} | Recruiter Response: {row['recruiter_response_rate']}")

if __name__ == "__main__":
    main()
