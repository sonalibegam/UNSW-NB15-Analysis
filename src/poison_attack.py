import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

def main():
    print("Loading clean dataset...")
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    df = pd.read_parquet(dataset_path)
    
    # ---------------------------------------------------------
    # LABEL FLIPPING ATTACK (5% Poisoning)
    # ---------------------------------------------------------
    print("Simulating Label Flipping Attack (5%)...")
    poison_ratio = 0.05
    n_poison = int(len(df) * poison_ratio)
    
    # Randomly select 5% of the indices
    np.random.seed(42) # For reproducibility
    poison_indices = np.random.choice(df.index, n_poison, replace=False)
    
    # Flip the labels (1 becomes 0, 0 becomes 1)
    # Since labels are binary (0 and 1), we can just do 1 - label
    df_poisoned = df.copy()
    df_poisoned.loc[poison_indices, "label"] = 1 - df_poisoned.loc[poison_indices, "label"]
    
    # Save the poisoned dataset
    poisoned_dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_poisoned_5pct.parquet")
    print(f"Saving poisoned dataset to {poisoned_dataset_path}...")
    df_poisoned.to_parquet(poisoned_dataset_path)
    
    # ---------------------------------------------------------
    # MODEL PREPARATION & TRAINING
    # ---------------------------------------------------------
    print("Preparing features and labels...")
    drop_cols = ["label", "attack_cat"]
    if "id" in df_poisoned.columns:
        drop_cols.append("id")
        
    X = df_poisoned.drop(columns=drop_cols)
    y = df_poisoned["label"]
    
    print("Encoding categorical features...")
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X.columns]
    X = pd.get_dummies(X, columns=cols_to_encode, drop_first=True)
    
    print("Splitting data into 80% train and 20% test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Random Forest Classifier on POISONED data...")
    start_time = time.time()
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")
    
    # ---------------------------------------------------------
    # EVALUATION
    # ---------------------------------------------------------
    print("Evaluating model...")
    y_pred = rf.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*40)
    print("    5% POISONED MODEL RESULTS")
    print("="*40)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1 Score:  {f1:.4f} ({f1*100:.2f}%)")
    print("-" * 40)
    print("Confusion Matrix:")
    print(cm)
    print("="*40)

if __name__ == "__main__":
    main()
