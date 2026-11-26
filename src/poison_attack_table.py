import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import time

def evaluate_poison_rate(df, poison_ratio):
    print(f"\n{'='*50}")
    print(f"RUNNING EXPERIMENT: {poison_ratio*100:.0f}% POISONING")
    print(f"{'='*50}")
    
    n_poison = int(len(df) * poison_ratio)
    
    # 1. Poison Data
    np.random.seed(42) 
    poison_indices = np.random.choice(df.index, n_poison, replace=False)
    
    df_poisoned = df.copy()
    df_poisoned.loc[poison_indices, "label"] = 1 - df_poisoned.loc[poison_indices, "label"]
    
    # Optional: Save poisoned datasets 
    # dataset_path = f"UNSW_NB15_poisoned_{int(poison_ratio*100)}pct.parquet"
    # df_poisoned.to_parquet(dataset_path)
    
    # 2. Prepare Data
    drop_cols = ["label", "attack_cat"]
    if "id" in df_poisoned.columns:
        drop_cols.append("id")
        
    X = df_poisoned.drop(columns=drop_cols)
    y = df_poisoned["label"]
    
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X.columns]
    X = pd.get_dummies(X, columns=cols_to_encode, drop_first=True)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 3. Train Model
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    
    # 4. Evaluate
    y_pred = rf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred) * 100
    prec = precision_score(y_test, y_pred) * 100
    rec = recall_score(y_test, y_pred) * 100
    f1 = f1_score(y_test, y_pred) * 100
    
    print(f"Accuracy:  {acc:.2f}%")
    print(f"Precision: {prec:.2f}%")
    print(f"Recall:    {rec:.2f}%")
    print(f"F1 Score:  {f1:.2f}%")
    
    return acc, prec, rec, f1

def main():
    print("Loading clean dataset...")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    df = pd.read_parquet(dataset_path)
    
    # Baseline for reference
    # Baseline: 95.11, 95.30, 97.64, 96.45
    rates = [0.10, 0.15]
    results = {}
    
    for r in rates:
        acc, prec, rec, f1 = evaluate_poison_rate(df, r)
        results[f"{int(r*100)}%"] = {"Accuracy": acc, "Precision": prec, "Recall": rec, "F1": f1}
        
    print("\n\n" + "="*60)
    print("FINAL EXPERIMENT RESULTS TABLE")
    print("="*60)
    print(f"{'Poison Rate':<15} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1 Score':<10}")
    print("-" * 65)
    print(f"{'0% (Clean)':<15} | {'95.11%':<10} | {'95.30%':<10} | {'97.64%':<10} | {'96.45%':<10}")
    print(f"{'5%':<15} | {'72.65%':<10} | {'72.77%':<10} | {'85.90%':<10} | {'78.79%':<10}")
    for rate_str, metrics in results.items():
         print(f"{rate_str:<15} | {metrics['Accuracy']:.2f}%{' ':>4} | {metrics['Precision']:.2f}%{' ':>4} | {metrics['Recall']:.2f}%{' ':>4} | {metrics['F1']:.2f}%{' ':>4}")
    print("="*60)

if __name__ == "__main__":
    main()
