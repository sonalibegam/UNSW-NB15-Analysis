import os
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("Loading clean dataset to generate 15% poisoned data...")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    df = pd.read_parquet(dataset_path)
    
    # ---------------------------------------------------------
    # GENERATE 15% POISONED DATASET
    # ---------------------------------------------------------
    print("Simulating Label Flipping Attack (15%)...")
    poison_ratio = 0.15
    n_poison = int(len(df) * poison_ratio)
    
    np.random.seed(42) # For reproducibility
    poison_indices = np.random.choice(df.index, n_poison, replace=False)
    
    df_poisoned = df.copy()
    # Keep track of true poisoned indices for evaluation
    df_poisoned['is_poisoned'] = 0
    df_poisoned.loc[poison_indices, 'is_poisoned'] = 1
    
    df_poisoned.loc[poison_indices, "label"] = 1 - df_poisoned.loc[poison_indices, "label"]
    
    # Optional: Save poisoned dataset
    poisoned_dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_poisoned_15pct.parquet")
    if not os.path.exists(poisoned_dataset_path):
        print(f"Saving poisoned dataset to {poisoned_dataset_path}...")
        # Save a copy without the 'is_poisoned' flag for pure loading if needed later
        df_to_save = df_poisoned.drop(columns=['is_poisoned'])
        df_to_save.to_parquet(poisoned_dataset_path)

    # ---------------------------------------------------------
    # DATA PREPARATION (for Isolation Forest)
    # ---------------------------------------------------------
    print("Preparing features for Isolation Forest...")
    drop_cols = ["label", "attack_cat", "is_poisoned"]
    if "id" in df_poisoned.columns:
        drop_cols.append("id")
        
    X = df_poisoned.drop(columns=drop_cols)
    
    # Encode categorical features
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X.columns]
    X = pd.get_dummies(X, columns=cols_to_encode, drop_first=True)
    
    # ---------------------------------------------------------
    # ISOLATION FOREST - COMPONENT A
    # ---------------------------------------------------------
    print("Running Isolation Forest...")
    # Isolation forest hyperparameters can be tuned. For now using defaults.
    # contamination parameter isn't strictly necessary if we just want raw scores, 
    # but let's just compute the anomaly scores.
    n_estimators = 100
    clf = IsolationForest(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    
    # Fit the model
    clf.fit(X)
    
    # decision_function returns average anomaly score of X of the base classifiers.
    # The anomaly score of the input samples. The lower, the more abnormal.
    # We want Anomaly Score A where higher = more anomalous.
    # standardizing to a 0-1 range where 1 is highly anomalous.
    
    print("Generating Anomaly Scores...")
    scores = clf.decision_function(X)
    
    # Scikit-learn's decision_function score is:
    # negative for anomalies, positive for normal points.
    # Range is roughly [-0.5, 0.5]
    # We invert it so higher is more anomalous, and scale it roughly to 0-1
    # A simple inversion:
    inverted_scores = -scores
    
    # Min-max scaling so anomaly score is between 0 and 1
    min_score = inverted_scores.min()
    max_score = inverted_scores.max()
    anomaly_scores_scaled = (inverted_scores - min_score) / (max_score - min_score)
    
    # Add to dataframe
    df_poisoned['anomaly_score_A'] = anomaly_scores_scaled
    
    # ---------------------------------------------------------
    # ANALYSIS OF RESULTS
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("TOP 20 MOST SUSPICIOUS SAMPLES (Highest Anomaly Score)")
    print("="*50)
    
    top_20 = df_poisoned.sort_values(by='anomaly_score_A', ascending=False).head(20)
    
    # Display index, anomaly score, true label, flipped label, and whether it was poisoned
    display_df = top_20[['anomaly_score_A', 'is_poisoned', 'label']]
    display_df = display_df.rename(columns={'label': 'current_label'})
    
    print(f"{'Record ID':<10} | {'Anomaly Score':<15} | {'Was Poisoned?':<15} | {'Label':<5}")
    print("-" * 55)
    for idx, row in display_df.iterrows():
        was_poisoned = "Yes" if row['is_poisoned'] == 1 else "No"
        print(f"{idx:<10} | {row['anomaly_score_A']:<15.4f} | {was_poisoned:<15} | {int(row['current_label']):<5}")
        
    print("\n" + "="*50)
    print("ANOMALY SCORE DISTRIBUTION")
    print("="*50)
    
    avg_score_clean = df_poisoned[df_poisoned['is_poisoned'] == 0]['anomaly_score_A'].mean()
    avg_score_poisoned = df_poisoned[df_poisoned['is_poisoned'] == 1]['anomaly_score_A'].mean()
    
    print(f"Average Anomaly Score (Clean samples):    {avg_score_clean:.4f}")
    print(f"Average Anomaly Score (Poisoned samples): {avg_score_poisoned:.4f}")
    
    # Output distribution summary
    print("\nDistribution percentiles:")
    print(df_poisoned['anomaly_score_A'].describe(percentiles=[0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))
    print("\nComponent A implementation complete! Results are ready for review.")

if __name__ == "__main__":
    main()