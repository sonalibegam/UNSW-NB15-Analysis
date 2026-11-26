import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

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

    # ---------------------------------------------------------
    # DATA PREPARATION (for Random Forest)
    # ---------------------------------------------------------
    print("Preparing features for Random Forest...")
    drop_cols = ["label", "attack_cat", "is_poisoned"]
    if "id" in df_poisoned.columns:
        drop_cols.append("id")
        
    X = df_poisoned.drop(columns=drop_cols)
    y = df_poisoned["label"]
    
    # Encode categorical features
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X.columns]
    X = pd.get_dummies(X, columns=cols_to_encode, drop_first=True)
    
    # ---------------------------------------------------------
    # RANDOM FOREST - COMPONENT C (Confidence Score)
    # ---------------------------------------------------------
    print("Training Random Forest with OOB (Out-of-Bag) scoring...")
    # Using oob_score=True so we can get unbiased probabilities for the training set!
    rf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True, n_jobs=-1)
    rf.fit(X, y)
    
    print("Generating Confidence Scores...")
    # rf.oob_decision_function_ gives predict_proba() for the training samples without data leakage. 
    # Shape is (n_samples, n_classes).
    oob_probs = rf.oob_decision_function_
    
    # We define Confidence Score C as the probability the model assigns to the recorded label.
    # If the label is poisoned, the model will likely assign it a low probability!
    # oob_probs ranges from 0 to 1.
    conf_scores = oob_probs[np.arange(len(y)), y.values]
    
    df_poisoned['confidence_score_C'] = conf_scores
    
    # ---------------------------------------------------------
    # ANALYSIS OF RESULTS
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("TOP 20 MOST SUSPICIOUS SAMPLES (Lowest Confidence Score)")
    print("="*50)
    
    # Low confidence = Suspicious
    top_20 = df_poisoned.sort_values(by='confidence_score_C', ascending=True).head(20)
    
    display_df = top_20[['confidence_score_C', 'is_poisoned', 'label']]
    display_df = display_df.rename(columns={'label': 'current_label'})
    
    print(f"{'Record ID':<10} | {'Confidence C':<15} | {'Was Poisoned?':<15} | {'Label':<5}")
    print("-" * 55)
    for idx, row in display_df.iterrows():
        was_poisoned = "Yes" if row['is_poisoned'] == 1 else "No"
        print(f"{idx:<10} | {row['confidence_score_C']:<15.4f} | {was_poisoned:<15} | {int(row['current_label']):<5}")
        
    print("\n" + "="*50)
    print("CONFIDENCE SCORE DISTRIBUTION")
    print("="*50)
    
    avg_score_clean = df_poisoned[df_poisoned['is_poisoned'] == 0]['confidence_score_C'].mean()
    avg_score_poisoned = df_poisoned[df_poisoned['is_poisoned'] == 1]['confidence_score_C'].mean()
    
    print(f"Average Confidence (Clean samples):    {avg_score_clean:.4f}")
    print(f"Average Confidence (Poisoned samples): {avg_score_poisoned:.4f}")
    
    print("\nDistribution percentiles:")
    print(df_poisoned['confidence_score_C'].describe(percentiles=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75]))
    print("\nComponent C implementation complete!")

if __name__ == "__main__":
    main()