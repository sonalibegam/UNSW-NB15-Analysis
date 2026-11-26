import os
import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
import time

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
    # DATA PREPARATION (for KNN)
    # ---------------------------------------------------------
    print("Preparing features for KNN...")
    drop_cols = ["label", "attack_cat", "is_poisoned"]
    if "id" in df_poisoned.columns:
        drop_cols.append("id")
        
    X = df_poisoned.drop(columns=drop_cols)
    y = df_poisoned["label"].values
    
    # Encode categorical features
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X.columns]
    X = pd.get_dummies(X, columns=cols_to_encode, drop_first=True)
    
    # KNN is very sensitive to feature scales, so we MUST standardize
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # ---------------------------------------------------------
    # K-NEAREST NEIGHBORS - COMPONENT S (Similarity Score)
    # ---------------------------------------------------------
    print("Running K-Nearest Neighbors (k=10)...")
    start_time = time.time()
    
    # We use k=11 to get the 10 nearest neighbors, because the closest 
    # neighbor to any point is the point itself (distance=0). 
    # We'll ignore the first result.
    k_neighbors = 10
    nn = NearestNeighbors(n_neighbors=k_neighbors + 1, n_jobs=-1, algorithm='auto')
    nn.fit(X_scaled)
    
    print("Finding neighbors and calculating Similarity Score (S)...")
    distances, indices = nn.kneighbors(X_scaled)
    
    # Ignore the first column (the point itself)
    neighbor_indices = indices[:, 1:]
    
    # Get the labels of the neighbors
    neighbor_labels = y[neighbor_indices]
    
    # Similarity Score S is the fraction of neighbors that share the SAME label
    # E.g., if a sample is labeled 1, but all 10 neighbors are 0, Similarity = 0.0
    y_expanded = y[:, np.newaxis]
    matches = (neighbor_labels == y_expanded)
    similarity_scores = matches.mean(axis=1) # Mean along the neighbor matches
    
    df_poisoned['similarity_score_S'] = similarity_scores
    print(f"KNN completed in {time.time() - start_time:.2f} seconds.")
    
    # ---------------------------------------------------------
    # ANALYSIS OF RESULTS
    # ---------------------------------------------------------
    print("\n" + "="*50)
    print("TOP 20 MOST SUSPICIOUS SAMPLES (Lowest Similarity Score)")
    print("="*50)
    
    # Low similarity = Strange sample (Neighbors have different labels)
    top_20 = df_poisoned.sort_values(by='similarity_score_S', ascending=True).head(20)
    
    display_df = top_20[['similarity_score_S', 'is_poisoned', 'label']]
    display_df = display_df.rename(columns={'label': 'current_label'})
    
    print(f"{'Record ID':<10} | {'Similarity S':<15} | {'Was Poisoned?':<15} | {'Label':<5}")
    print("-" * 55)
    for idx, row in display_df.iterrows():
        was_poisoned = "Yes" if row['is_poisoned'] == 1 else "No"
        print(f"{idx:<10} | {row['similarity_score_S']:<15.4f} | {was_poisoned:<15} | {int(row['current_label']):<5}")
        
    print("\n" + "="*50)
    print("SIMILARITY SCORE DISTRIBUTION")
    print("="*50)
    
    avg_score_clean = df_poisoned[df_poisoned['is_poisoned'] == 0]['similarity_score_S'].mean()
    avg_score_poisoned = df_poisoned[df_poisoned['is_poisoned'] == 1]['similarity_score_S'].mean()
    
    print(f"Average Similarity (Clean samples):    {avg_score_clean:.4f}")
    print(f"Average Similarity (Poisoned samples): {avg_score_poisoned:.4f}")
    
    print("\nDistribution percentiles:")
    print(df_poisoned['similarity_score_S'].describe(percentiles=[0.01, 0.05, 0.1, 0.25, 0.5, 0.75]))
    print("\nComponent S implementation complete!")

if __name__ == "__main__":
    main()