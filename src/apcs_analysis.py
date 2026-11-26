import os
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# ============================================================
# Best configuration from tuning: No A, C-Heavy (0.6C, 0.4S)
# ============================================================
BEST_CONFIG = {"name": "No A, C-Heavy (0.6C, 0.4S)", "wA": 0.0, "wC": 0.6, "wS": 0.4}
THRESHOLD   = 0.50

def evaluate_model(X_train, y_train, X_test, y_test):
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    return (
        accuracy_score(y_test, y_pred)  * 100,
        precision_score(y_test, y_pred) * 100,
        recall_score(y_test, y_pred)    * 100,
        f1_score(y_test, y_pred)        * 100,
    )

def main():
    print("=" * 75)
    print("         APCS FILTERING ANALYSIS — No A, C-Heavy (0.6C, 0.4S)")
    print("         Threshold = 0.50  |  Poison Rate = 15%")
    print("=" * 75)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    current_dir = os.path.dirname(os.path.abspath(__file__))
    train_path  = os.path.join(current_dir, "..", "UNSW_NB15_training-set.parquet")
    test_path   = os.path.join(current_dir, "..", "UNSW_NB15_testing-set.parquet")

    print("\n[1/5] Loading datasets...")
    df      = pd.read_parquet(train_path)
    df_test = pd.read_parquet(test_path)

    # ------------------------------------------------------------------
    # 2. Inject 15 % label-flip poisoning
    # ------------------------------------------------------------------
    print("[2/5] Injecting 15% label-flip poisoning...")
    poison_ratio  = 0.15
    n_poison      = int(len(df) * poison_ratio)
    np.random.seed(42)
    poison_indices = np.random.choice(df.index, n_poison, replace=False)

    df_poisoned = df.copy()
    df_poisoned['is_poisoned'] = 0
    df_poisoned.loc[poison_indices, 'is_poisoned'] = 1
    df_poisoned.loc[poison_indices, 'label'] = 1 - df_poisoned.loc[poison_indices, 'label']

    y_train_poisoned = df_poisoned['label'].copy()
    y_test_clean     = df_test['label'].copy()

    total_poisoned = int(df_poisoned['is_poisoned'].sum())
    total_clean    = len(df_poisoned) - total_poisoned
    print(f"   Total training samples : {len(df_poisoned):>8,}")
    print(f"   Poisoned               : {total_poisoned:>8,}  ({total_poisoned/len(df_poisoned)*100:.1f}%)")
    print(f"   Clean                  : {total_clean:>8,}  ({total_clean/len(df_poisoned)*100:.1f}%)")

    # ------------------------------------------------------------------
    # 3. Feature engineering
    # ------------------------------------------------------------------
    print("[3/5] Encoding features...")
    drop_cols = ['label', 'attack_cat', 'is_poisoned']
    if 'id' in df_poisoned.columns:
        drop_cols.append('id')

    X_train_raw = df_poisoned.drop(columns=drop_cols, errors='ignore')
    X_test_raw  = df_test.drop(columns=['label', 'attack_cat', 'id'], errors='ignore')

    categorical_cols  = ['proto', 'service', 'state']
    cols_to_encode    = [c for c in categorical_cols if c in X_train_raw.columns]
    X_train_enc = pd.get_dummies(X_train_raw, columns=cols_to_encode, drop_first=True)
    X_test_enc  = pd.get_dummies(X_test_raw,  columns=cols_to_encode, drop_first=True)
    X_train_enc, X_test_enc = X_train_enc.align(X_test_enc, join='left', axis=1, fill_value=0)

    # ------------------------------------------------------------------
    # 4. Compute APCS components
    # ------------------------------------------------------------------
    print("[4/5] Computing APCS components (A, C, S)...")

    # Component A — Isolation Forest anomaly score
    print("   -> Component A: IsolationForest...")
    iso = IsolationForest(n_estimators=50, random_state=42, n_jobs=-1, max_samples=2048)
    iso.fit(X_train_enc)
    scores_A   = -iso.decision_function(X_train_enc)
    anomaly_A  = (scores_A - scores_A.min()) / (scores_A.max() - scores_A.min())

    # Component C — OOB confidence score
    print("   -> Component C: RandomForest OOB confidence...")
    rf_conf = RandomForestClassifier(n_estimators=50, random_state=42, oob_score=True, n_jobs=-1)
    rf_conf.fit(X_train_enc, y_train_poisoned)
    confidence_C = rf_conf.oob_decision_function_[
        np.arange(len(y_train_poisoned)), y_train_poisoned.values
    ]

    # Component S — Label similarity via OOB prediction agreement
    # Instead of expensive KNN, we use the RF OOB predicted label vs the recorded
    # label as a proxy for neighbourhood consistency. If the OOB prediction
    # disagrees with the recorded label, the sample is likely mislabelled (poisoned).
    print("   -> Component S: OOB prediction agreement (fast approximation)...")
    oob_predicted_label = np.argmax(rf_conf.oob_decision_function_, axis=1)
    similarity_S = (oob_predicted_label == y_train_poisoned.values).astype(float)

    # Composite APCS score — best config: wA=0, wC=0.6, wS=0.4
    wA, wC, wS = BEST_CONFIG['wA'], BEST_CONFIG['wC'], BEST_CONFIG['wS']
    apcs = (wA * (1 - anomaly_A)) + (wC * confidence_C) + (wS * similarity_S)

    # ------------------------------------------------------------------
    # 5. Filtering & analysis
    # ------------------------------------------------------------------
    print("[5/5] Analysing filter results...\n")

    sus_idx     = np.where(apcs <  THRESHOLD)[0]
    trusted_idx = np.where(apcs >= THRESHOLD)[0]

    is_poisoned_arr = df_poisoned['is_poisoned'].values

    # Confusion matrix of the filter
    poisoned_removed = int(is_poisoned_arr[sus_idx].sum())
    poisoned_kept    = total_poisoned - poisoned_removed
    clean_removed    = int((is_poisoned_arr[sus_idx] == 0).sum())
    clean_kept       = total_clean - clean_removed

    total_removed    = len(sus_idx)
    total_kept       = len(trusted_idx)

    # Rates
    detection_rate   = poisoned_removed / total_poisoned * 100   # TPR
    false_pos_rate   = clean_removed    / total_clean    * 100   # FPR  (clean flagged as suspicious)
    precision_filter = poisoned_removed / total_removed  * 100 if total_removed > 0 else 0

    # ------------------------------------------------------------------
    # Print filter confusion table
    # ------------------------------------------------------------------
    print("=" * 55)
    print("  FILTER CONFUSION TABLE")
    print("=" * 55)
    print(f"  {'Category':<28} {'Count':>8}  {'%':>7}")
    print("-" * 55)
    print(f"  {'Poisoned Removed (True Pos)':<28} {poisoned_removed:>8,}  {poisoned_removed/total_poisoned*100:>6.2f}%")
    print(f"  {'Poisoned Kept   (False Neg)':<28} {poisoned_kept:>8,}  {poisoned_kept/total_poisoned*100:>6.2f}%")
    print(f"  {'Clean Removed   (False Pos)':<28} {clean_removed:>8,}  {clean_removed/total_clean*100:>6.2f}%")
    print(f"  {'Clean Kept      (True Neg)':<28} {clean_kept:>8,}  {clean_kept/total_clean*100:>6.2f}%")
    print("-" * 55)
    print(f"  {'Total Removed':<28} {total_removed:>8,}  {total_removed/len(df_poisoned)*100:>6.2f}%")
    print(f"  {'Total Kept':<28} {total_kept:>8,}  {total_kept/len(df_poisoned)*100:>6.2f}%")
    print("=" * 55)

    # ------------------------------------------------------------------
    # Print detection & false-positive metrics
    # ------------------------------------------------------------------
    print()
    print("=" * 55)
    print("  KEY METRICS")
    print("=" * 55)
    print(f"  Detection Rate  (Poison TPR) : {detection_rate:>7.2f}%")
    print(f"  False Positive Rate (FPR)    : {false_pos_rate:>7.2f}%")
    print(f"  Filter Precision             : {precision_filter:>7.2f}%")
    print("=" * 55)

    # ------------------------------------------------------------------
    # Model performance comparison
    # ------------------------------------------------------------------
    print()
    print("[EVALUATING MODEL PERFORMANCE]")
    print("  -> Training on poisoned data (baseline)...")
    b_acc, b_prec, b_rec, b_f1 = evaluate_model(
        X_train_enc, y_train_poisoned, X_test_enc, y_test_clean
    )

    print("  -> Training on APCS-filtered data...")
    X_clean = X_train_enc.iloc[trusted_idx]
    y_clean = y_train_poisoned.iloc[trusted_idx]
    f_acc, f_prec, f_rec, f_f1 = evaluate_model(
        X_clean, y_clean, X_test_enc, y_test_clean
    )

    print()
    print("=" * 75)
    print("  MODEL PERFORMANCE COMPARISON")
    print("=" * 75)
    print(f"  {'Configuration':<35} | {'Accuracy':>9} | {'Precision':>9} | {'Recall':>7} | {'F1':>7}")
    print("-" * 75)
    print(f"  {'Baseline (15% poisoned, no filter)':<35} | {b_acc:>8.2f}% | {b_prec:>8.2f}% | {b_rec:>6.2f}% | {b_f1:>6.2f}%")
    print(f"  {'APCS Filtered (No A, C-Heavy)':<35} | {f_acc:>8.2f}% | {f_prec:>8.2f}% | {f_rec:>6.2f}% | {f_f1:>6.2f}%")
    print("=" * 75)

    # ------------------------------------------------------------------
    # Interpretation
    # ------------------------------------------------------------------
    print()
    print("=" * 75)
    print("  INTERPRETATION")
    print("=" * 75)
    fp_ratio = clean_removed / poisoned_removed if poisoned_removed > 0 else float('inf')
    print(f"  For every poisoned sample removed, {fp_ratio:.2f} clean samples were also removed.")
    print()
    if false_pos_rate > 10:
        print("  >> HIGH FALSE POSITIVE RATE detected.")
        print("     APCS is over-filtering: too many clean samples are being discarded.")
        print("     Recommendation: Raise the APCS threshold (e.g. 0.45 or 0.40)")
        print("     to reduce clean-data loss while maintaining acceptable detection.")
    elif false_pos_rate > 5:
        print("  >> MODERATE FALSE POSITIVE RATE.")
        print("     Some clean samples are lost but the filter is reasonably precise.")
    else:
        print("  >> LOW FALSE POSITIVE RATE.")
        print("     APCS is filtering accurately with minimal clean-data loss.")
    print()
    print("  This trade-off (Detection Rate vs Clean Data Preservation) is the")
    print("  central research finding of this project.")
    print("=" * 75)

if __name__ == "__main__":
    main()
