import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import time

def main():
    print("Loading dataset...")
    # Load dataset (using training-set.parquet for the 80/20 baseline evaluation)
    current_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    df = pd.read_parquet(dataset_path)
    
    # Step 1: Prepare Features and Labels
    # Drop "label" (target) and "attack_cat" (leakage)
    drop_cols = ["label", "attack_cat"]
    # Usually 'id' is also not a feature, drop it if present
    if "id" in df.columns:
        drop_cols.append("id")
        
    X = df.drop(columns=drop_cols)
    y = df["label"]
    
    # Step 2: Encode Categorical Columns
    # proto, service, state are categorical text features in UNSW-NB15
    print("Encoding categorical features...")
    categorical_cols = ["proto", "service", "state"]
    cols_to_encode = [col for col in categorical_cols if col in X.columns]
    X = pd.get_dummies(X, columns=cols_to_encode, drop_first=True)
    
    # Step 3: Train-Test Split (80% Training, 20% Testing)
    print("Splitting data into 80% train and 20% test...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Step 4: Train Random Forest
    print("Training Random Forest Classifier... (This might take a moment)")
    start_time = time.time()
    rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")
    
    # Step 5: Evaluate
    print("Evaluating baseline model...")
    y_pred = rf.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print("\n" + "="*40)
    print("       BASELINE MODEL RESULTS")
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
