import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

def evaluate_model(X_train, y_train, X_test, y_test):
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    return acc, prec, rec, f1

def main():
    print("="*85)
    print("                APCS WEIGHT TUNING EXPERIMENT (15% POISONING)  ")
    print("="*85)

    # 1. Load Data
    current_dir = os.path.dirname(os.path.abspath(__file__))
    train_path = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    test_path = os.path.join(current_dir, "..", "UNSW_NB15_testing-set.parquet")

    df = pd.read_parquet(train_path)
    df_test = pd.read_parquet(test_path)

    # 2. Poison 15%
    poison_ratio = 0.15
    n_poison = int(len(df) * poison_ratio)
    np.random.seed(42)
    poison_indices = np.random.choice(df.index, n_poison, replace=False)

    df_poisoned = df.copy()
    df_poisoned['is_poisoned'] = 0
    df_poisoned.loc[poison_indices, 'is_poisoned'] = 1
    df_poisoned.loc[poison_indices, "label"] = 1 - df_poisoned.loc[poison_indices, "label"]

    y_train_poisoned = df_poisoned["label"].copy()
    y_test_clean = df_test["label"].copy()

    # 3. Extract Features
    drop_cols = ["label", "attack_cat", "is_poisoned"]
    if "id" in df_poisoned.columns: drop_cols.append("id")
    X_train_raw = df_poisoned.drop(columns=drop_cols, errors='ignore')
    X_test_raw = df_test.drop(columns=["label", "attack_cat", "id"], errors='ignore')

    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X_train_raw.columns]
    
    X_train_enc = pd.get_dummies(X_train_raw, columns=cols_to_encode, drop_first=True)
    X_test_enc = pd.get_dummies(X_test_raw, columns=cols_to_encode, drop_first=True)
    X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join='left', axis=1, fill_value=0)

    # ==========================================
    # PRECOMPUTE COMPONENTS (Done Once to Save Time)
    # ==========================================
    print("\n[PRECOMPUTING COMPONENTS (A, C, S)...]")
    
    # Component A
    iso = IsolationForest(n_estimators=50, random_state=42, n_jobs=-1, max_samples=2048)
    iso.fit(X_train_enc)
    scores_A = -iso.decision_function(X_train_enc)
    anomaly_A = (scores_A - scores_A.min()) / (scores_A.max() - scores_A.min())

    # Component C
    rf_conf = RandomForestClassifier(n_estimators=50, random_state=42, oob_score=True, n_jobs=-1)
    rf_conf.fit(X_train_enc, y_train_poisoned)
    confidence_C = rf_conf.oob_decision_function_[np.arange(len(y_train_poisoned)), y_train_poisoned.values]

    # Component S
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_enc)
    nn = NearestNeighbors(n_neighbors=11, n_jobs=-1, algorithm='ball_tree')
    nn.fit(X_train_scaled)
    _, indices = nn.kneighbors(X_train_scaled)
    neighbor_indices = indices[:, 1:]
    neighbor_labels = y_train_poisoned.values[neighbor_indices]
    matches = (neighbor_labels == y_train_poisoned.values[:, np.newaxis])
    similarity_S = matches.mean(axis=1)

    print("Components computed successfully!")

    # ==========================================
    # TUNING CONFIGURATIONS
    # ==========================================
    weight_configs = [
        {"name": "Original (0.4A, 0.3C, 0.3S)", "wA": 0.4, "wC": 0.3,  "wS": 0.3},
        {"name": "Low A (0.1A, 0.45C, 0.45S)",  "wA": 0.1, "wC": 0.45, "wS": 0.45},
        {"name": "No A, Bal (0.5C, 0.5S)",      "wA": 0.0, "wC": 0.5,  "wS": 0.5},
        {"name": "No A, C-Hvy (0.6C, 0.4S)",    "wA": 0.0, "wC": 0.6,  "wS": 0.4},
        {"name": "No A, S-Hvy (0.4C, 0.6S)",    "wA": 0.0, "wC": 0.4,  "wS": 0.6}
    ]

    threshold = 0.50
    total_poisons = df_poisoned['is_poisoned'].sum()

    results = []
    
    print("\n[EVALUATING BASELINE (No filtering)]")
    b_acc, b_prec, b_rec, b_f1 = evaluate_model(X_train_enc, y_train_poisoned, X_test_enc, y_test_clean)
    results.append({
        "Config": "Baseline (15% Poison)", 
        "Det Rate": "N/A", 
        "Acc": b_acc, "Prec": b_prec, "Rec": b_rec, "F1": b_f1
    })

    print("\n[RUNNING TUNING EXPERIMENTS]")
    for config in weight_configs:
        start_t = time.time()
        print(f"-> Testing {config['name']}...")
        wA, wC, wS = config["wA"], config["wC"], config["wS"]
        
        apcs = (wA * (1 - anomaly_A)) + (wC * confidence_C) + (wS * similarity_S)
        
        sus_idx = np.where(apcs < threshold)[0]
        trusted_idx = np.where(apcs >= threshold)[0]
        
        poisons_caught = df_poisoned.iloc[sus_idx]['is_poisoned'].sum()
        det_rate = (poisons_caught / total_poisons) * 100
        
        X_clean = X_train_enc.iloc[trusted_idx]
        y_clean = y_train_poisoned.iloc[trusted_idx]
        
        acc, prec, rec, f1 = evaluate_model(X_clean, y_clean, X_test_enc, y_test_clean)
        
        results.append({
            "Config": config["name"],
            "Det Rate": f"{det_rate:.2f}%",
            "Acc": acc, "Prec": prec, "Rec": rec, "F1": f1
        })
        print(f"   Completed in {time.time() - start_t:.2f}s")

    print("\n\n" + "="*95)
    print("                              TUNING EXPERIMENT RESULTS")
    print("="*95)
    print(f"{'Configuration':<30} | {'Det Rate':<10} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1':<10}")
    print("-" * 95)
    for r in results:
        print(f"{r['Config']:<30} | {r['Det Rate']:<10} | {r['Acc']:9.2f}% | {r['Prec']:9.2f}% | {r['Rec']:9.2f}% | {r['F1']:9.2f}%")
    print("="*95)

if __name__ == "__main__":
    main()