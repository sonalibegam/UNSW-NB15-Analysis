import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

def evaluate_model(X_train, y_train, X_test, y_test, title):
    print(f"\nTraining model for {title}...")
    start_time = time.time()
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    
    print(f"[{title}] Training completed in {time.time() - start_time:.2f} seconds.")
    print(f"[{title}] Results -> Accuracy: {acc:.2f}%, Precision: {prec:.2f}%, Recall: {rec:.2f}%, F1: {f1:.2f}%")
    return acc, prec, rec, f1

def main():
    print("="*60)
    print("  APCS FULL FRAMEWORK IMPLEMENTATION (15% POISONING)  ")
    print("="*60)
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    test_dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_testing-set.parquet")
    
    # ---------------------------------------------------------
    # 1. LOAD AND POISON DATA (15%)
    # ---------------------------------------------------------
    print("\n[Step 1] Loading clean dataset and generating 15% poisoned training data...")
    df = pd.read_parquet(dataset_path)
    
    poison_ratio = 0.15
    n_poison = int(len(df) * poison_ratio)
    
    np.random.seed(42) # For reproducibility
    poison_indices = np.random.choice(df.index, n_poison, replace=False)
    
    df_poisoned = df.copy()
    df_poisoned['is_poisoned'] = 0
    df_poisoned.loc[poison_indices, 'is_poisoned'] = 1
    df_poisoned.loc[poison_indices, "label"] = 1 - df_poisoned.loc[poison_indices, "label"]

    # Test dataset (remains completely clean)
    df_test = pd.read_parquet(test_dataset_path)
    
    # Process train and test together structurally
    drop_cols = ["label", "attack_cat", "is_poisoned"] if "is_poisoned" in df_poisoned.columns else ["label", "attack_cat"]
    if "id" in df_poisoned.columns: drop_cols.append("id")
    
    y_train_poisoned = df_poisoned["label"].copy()
    y_test_clean = df_test["label"].copy()
    
    # We drop columns that are not features
    X_train_raw = df_poisoned.drop(columns=drop_cols, errors='ignore')
    X_test_raw = df_test.drop(columns=["label", "attack_cat", "id"], errors='ignore')
    
    print("[Step 2] Encoding categorical features...")
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X_train_raw.columns]
    
    # Align train and test dummy columns
    X_train_enc = pd.get_dummies(X_train_raw, columns=cols_to_encode, drop_first=True)
    X_test_enc = pd.get_dummies(X_test_raw, columns=cols_to_encode, drop_first=True)
    X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join='left', axis=1, fill_value=0)
    
    # ---------------------------------------------------------
    # BASELINE: TRAIN ON RAW POISONED DATA
    # ---------------------------------------------------------
    evaluate_model(X_train_enc, y_train_poisoned, X_test_enc, y_test_clean, "15% Poisoned Baseline")

    # ---------------------------------------------------------
    # 2. CALCULATE COMPONENT A (Anomaly Score)
    # ---------------------------------------------------------
    print("\n[Step 3] Calculating Component A (Anomaly Score)...")
    iso_forest = IsolationForest(n_estimators=100, random_state=42, n_jobs=-1)
    iso_forest.fit(X_train_enc)
    scores = iso_forest.decision_function(X_train_enc)
    inverted_scores = -scores
    min_s, max_s = inverted_scores.min(), inverted_scores.max()
    anomaly_A = (inverted_scores - min_s) / (max_s - min_s)

    # ---------------------------------------------------------
    # 3. CALCULATE COMPONENT C (Confidence Score)
    # ---------------------------------------------------------
    print("[Step 4] Calculating Component C (Confidence Score)...")
    rf_conf = RandomForestClassifier(n_estimators=100, random_state=42, oob_score=True, n_jobs=-1)
    rf_conf.fit(X_train_enc, y_train_poisoned)
    oob_probs = rf_conf.oob_decision_function_
    confidence_C = oob_probs[np.arange(len(y_train_poisoned)), y_train_poisoned.values]

    # ---------------------------------------------------------
    # 4. CALCULATE COMPONENT S (Similarity Score)
    # ---------------------------------------------------------
    print("[Step 5] Calculating Component S (Similarity Score)...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    
    nn = NearestNeighbors(n_neighbors=11, n_jobs=-1, algorithm='auto')
    nn.fit(X_train_scaled)
    _, indices = nn.kneighbors(X_train_scaled)
    
    neighbor_indices = indices[:, 1:] # Drop self
    neighbor_labels = y_train_poisoned.values[neighbor_indices]
    y_expanded = y_train_poisoned.values[:, np.newaxis]
    matches = (neighbor_labels == y_expanded)
    similarity_S = matches.mean(axis=1)

    # ---------------------------------------------------------
    # 5. CALCULATE FULL APCS SCORE
    # ---------------------------------------------------------
    print("\n[Step 6] Calculating final APCS Score...")
    # APCS = 0.4(1 - A) + 0.3*C + 0.3*S
    apcs_scores = 0.4 * (1 - anomaly_A) + 0.3 * confidence_C + 0.3 * similarity_S
    
    df_poisoned['APCS_Score'] = apcs_scores
    
    # ---------------------------------------------------------
    # 6. SANITIZE DATASET (Filter out low trust records)
    # ---------------------------------------------------------
    print("[Step 7] Filtering Dataset using APCS threshold...")
    # Records with high APCS are highly trusted. 
    # Let's drop the bottom X% most suspicious records, or drop anything under a threshold.
    # APCS values range generally from 0 to 1. 0.5 is a logical middle ground threshold.
    threshold = 0.50
    trusted_indices = df_poisoned[df_poisoned['APCS_Score'] >= threshold].index
    suspicious_indices = df_poisoned[df_poisoned['APCS_Score'] < threshold].index
    
    print(f"Initial Records: {len(df_poisoned)}")
    print(f"Trusted Records (Kept): {len(trusted_indices)}")
    print(f"Suspicious Records (Dropped): {len(suspicious_indices)}")
    
    # See how many real poisons we caught
    poisons_caught = df_poisoned.loc[suspicious_indices, 'is_poisoned'].sum()
    total_poisons = df_poisoned['is_poisoned'].sum()
    print(f"Total Poisoned Records in Dataset: {total_poisons}")
    print(f"Poisoned Records Filtered Out: {poisons_caught} (Detection Rate: {(poisons_caught/total_poisons)*100:.2f}%)")

    # ---------------------------------------------------------
    # 7. RETRAIN ON APCS-CLEANED DATASET
    # ---------------------------------------------------------
    print("\n[Step 8] Retraining Model on APCS-Sanitized Dataset...")
    X_train_clean = X_train_enc.loc[trusted_indices]
    y_train_clean = y_train_poisoned.loc[trusted_indices]
    
    evaluate_model(X_train_clean, y_train_clean, X_test_enc, y_test_clean, "APCS-Sanitized Model")
    
    print("\n" + "="*60)
    print("                EXPERIMENT COMPLETE")
    print("="*60)

if __name__ == "__main__":
    main()