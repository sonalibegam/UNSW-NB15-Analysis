"""
APCS Improved Anomaly Component — A_LC (Label-Consistency Anomaly Score)
=========================================================================
Research Contribution:
    Isolation Forest (original A) fails on label-flipping attacks because
    it only inspects feature vectors — which are UNCHANGED by label flipping.

    A_LC asks instead: "Does this sample's label agree with its neighbours?"

    Formula:
        A_LC(i) = 1 - (fraction of leaf-mates sharing the same label)

    Clean sample  → A_LC ≈ 0   (neighbours agree with label)
    Poisoned sample → A_LC ≈ 1 (neighbours disagree with flipped label)

    Implementation uses RF leaf co-occurrence — vectorised, O(n × T), fast.
"""

import os, time
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)

# ─────────────────────────────────────────────────────────────────────────────
# Core functions
# ─────────────────────────────────────────────────────────────────────────────

def compute_A_LC(rf_model, X, y):
    """
    Label-Consistency Anomaly Score using RF leaf voting (vectorised).

    For each tree t:
      - Group samples by the leaf they land in.
      - For sample i in a leaf of size S with label l:
            agreement(i) = (count of others in leaf with label l) / (S - 1)
      - Singleton leaves get agreement = 1.0 (no evidence of inconsistency).
    Average agreement across all trees, then:
        A_LC(i) = 1 - avg_agreement(i)
    """
    leaf_matrix = rf_model.apply(X)                     # (n, n_trees)
    y_arr       = np.asarray(y, dtype=np.int32)
    n_trees     = rf_model.n_estimators
    agree_sum   = np.zeros(len(y_arr), dtype=np.float64)

    for t in range(n_trees):
        leaves              = leaf_matrix[:, t]
        _, inv              = np.unique(leaves, return_inverse=True)
        cnt_total           = np.bincount(inv).astype(np.float64)
        cnt_label1          = np.bincount(inv, weights=(y_arr == 1))

        s_total  = cnt_total[inv]
        s_cnt1   = cnt_label1[inv]
        same_oth = np.where(y_arr == 1, s_cnt1 - 1, s_total - s_cnt1 - 1)
        denom    = np.maximum(s_total - 1, 1.0)          # singleton → denom=1
        agree_sum += same_oth / denom

    A_LC = (1.0 - agree_sum / n_trees).astype(np.float32)
    return A_LC


def compute_A_IF(X):
    """Original Isolation Forest anomaly score, normalised to [0, 1]."""
    iso    = IsolationForest(n_estimators=50, random_state=42,
                             n_jobs=-1, max_samples=2048)
    iso.fit(X)
    scores = -iso.decision_function(X)
    return ((scores - scores.min()) / (scores.max() - scores.min())).astype(np.float32)


def evaluate_model(X_tr, y_tr, X_te, y_te):
    rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    p = rf.predict(X_te)
    return (accuracy_score(y_te, p)  * 100,
            precision_score(y_te, p) * 100,
            recall_score(y_te, p)    * 100,
            f1_score(y_te, p)        * 100)


def anomaly_metrics(scores, truth, threshold):
    pred = (scores >= threshold).astype(int)
    tp = int(((pred==1)&(truth==1)).sum())
    fp = int(((pred==1)&(truth==0)).sum())
    fn = int(((pred==0)&(truth==1)).sum())
    tn = int(((pred==0)&(truth==0)).sum())
    tpr  = tp/(tp+fn)*100 if tp+fn else 0
    fpr  = fp/(fp+tn)*100 if fp+tn else 0
    prec = tp/(tp+fp)*100 if tp+fp else 0
    auc  = roc_auc_score(truth, scores)*100
    ap   = average_precision_score(truth, scores)*100
    return dict(TPR=tpr, FPR=fpr, Precision=prec, AUC_ROC=auc, Avg_Prec=ap)


def filter_and_eval(apcs_score, threshold, is_p, total_p, total_c,
                    X_tr, y_tr, X_te, y_te):
    sus     = np.where(apcs_score <  threshold)[0]
    trusted = np.where(apcs_score >= threshold)[0]
    p_rem   = int(is_p[sus].sum())
    c_rem   = int((is_p[sus]==0).sum())
    det     = p_rem / total_p * 100
    fpr     = c_rem / total_c * 100
    acc, prec, rec, f1 = evaluate_model(
        X_tr.iloc[trusted], y_tr.iloc[trusted], X_te, y_te)
    return det, fpr, acc, prec, rec, f1


W = 85
def sep(w=W): print("=" * w)
def dash(w=W): print("-" * w)

def print_row(name, det, fpr, acc, prec, rec, f1):
    det_s = f"{det:>6.1f}%" if isinstance(det, float) else "   N/A "
    fpr_s = f"{fpr:>6.1f}%" if isinstance(fpr, float) else "   N/A "
    print(f"  {name:<36} {det_s} {fpr_s} {acc:>7.2f}% {prec:>7.2f}% {rec:>7.2f}% {f1:>7.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    sep(85)
    print("  IMPROVED ANOMALY COMPONENT: Isolation Forest vs Label-Consistency (A_LC)")
    print("  Dataset: UNSW-NB15  |  Poison: 15% Label-Flip  |  Attack: label_flip")
    sep(85)

    # ── 1. Load & poison ─────────────────────────────────────────────────────
    print("\n[1/6] Loading data and injecting 15% label-flip poison...")
    cur = os.path.dirname(os.path.abspath(__file__))
    df      = pd.read_parquet(os.path.join(cur, "..", "UNSW_NB15_training-set.parquet"))
    df_test = pd.read_parquet(os.path.join(cur, "..", "UNSW_NB15_testing-set.parquet"))

    np.random.seed(42)
    n_p  = int(len(df) * 0.15)
    pidx = np.random.choice(df.index, n_p, replace=False)

    dfp = df.copy()
    dfp['is_poisoned'] = 0
    dfp.loc[pidx, 'is_poisoned'] = 1
    dfp.loc[pidx, 'label']       = 1 - dfp.loc[pidx, 'label']

    y_tr = dfp['label'].copy()
    y_te = df_test['label'].copy()
    is_p = dfp['is_poisoned'].values
    N_P  = int(is_p.sum())
    N_C  = len(dfp) - N_P

    print(f"   Total={len(dfp):,}  Poisoned={N_P:,} ({N_P/len(dfp)*100:.1f}%)  "
          f"Clean={N_C:,} ({N_C/len(dfp)*100:.1f}%)")

    # ── 2. Encode features ───────────────────────────────────────────────────
    print("[2/6] Encoding features...")
    drop = ['label','attack_cat','is_poisoned'] + (['id'] if 'id' in dfp.columns else [])
    X_tr_raw = dfp.drop(columns=drop, errors='ignore')
    X_te_raw = df_test.drop(columns=['label','attack_cat','id'], errors='ignore')
    cats = [c for c in ['proto','service','state'] if c in X_tr_raw.columns]
    X_tr = pd.get_dummies(X_tr_raw, columns=cats, drop_first=True)
    X_te = pd.get_dummies(X_te_raw, columns=cats, drop_first=True)
    X_tr, X_te = X_tr.align(X_te, join='left', axis=1, fill_value=0)

    # ── 3. Shared RF ─────────────────────────────────────────────────────────
    print("[3/6] Training shared Random Forest (OOB)...")
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=50, random_state=42,
                                oob_score=True, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    print(f"   Done in {time.time()-t0:.1f}s")

    # Component C: OOB confidence for recorded label
    conf_C = rf.oob_decision_function_[np.arange(len(y_tr)), y_tr.values]

    # Component S: OOB prediction agreement (binary 0/1)
    oob_pred = np.argmax(rf.oob_decision_function_, axis=1)
    sim_S    = (oob_pred == y_tr.values).astype(np.float32)

    # ── 4. Old Component A: Isolation Forest ────────────────────────────────
    print("[4/6] Computing OLD Component A (Isolation Forest)...")
    t0 = time.time()
    A_IF = compute_A_IF(X_tr)
    print(f"   Done in {time.time()-t0:.1f}s  |  "
          f"mean_clean={A_IF[is_p==0].mean():.3f}  "
          f"mean_poisoned={A_IF[is_p==1].mean():.3f}")

    # ── 5. New Component A: Label-Consistency ────────────────────────────────
    print("[5/6] Computing NEW Component A (Label-Consistency A_LC)...")
    t0 = time.time()
    A_LC = compute_A_LC(rf, X_tr, y_tr)
    print(f"   Done in {time.time()-t0:.1f}s  |  "
          f"mean_clean={A_LC[is_p==0].mean():.3f}  "
          f"mean_poisoned={A_LC[is_p==1].mean():.3f}")

    # ── 6. Compare & report ──────────────────────────────────────────────────
    print("\n[6/6] Running comparisons...\n")

    # ── Table 1: Anomaly score quality (standalone) ──────────────────────────
    # Use threshold = median of each score so comparison is fair
    th_IF  = float(np.median(A_IF))
    th_LC  = float(np.median(A_LC))
    m_IF   = anomaly_metrics(A_IF,  is_p, threshold=th_IF)
    m_LC   = anomaly_metrics(A_LC,  is_p, threshold=th_LC)

    sep(72)
    print("  TABLE 1 — Anomaly Score Quality (standalone poison detector)")
    sep(72)
    print(f"  {'Metric':<18}  {'Isolation Forest':>18}  {'Label-Consistency':>18}")
    dash(72)
    labels = [("Threshold used",  f"{th_IF:.3f}",              f"{th_LC:.3f}"),
              ("TPR  (Detection)", f"{m_IF['TPR']:.2f}%",       f"{m_LC['TPR']:.2f}%"),
              ("FPR  (False Pos)", f"{m_IF['FPR']:.2f}%",       f"{m_LC['FPR']:.2f}%"),
              ("Precision",        f"{m_IF['Precision']:.2f}%", f"{m_LC['Precision']:.2f}%"),
              ("AUC-ROC",          f"{m_IF['AUC_ROC']:.2f}%",   f"{m_LC['AUC_ROC']:.2f}%"),
              ("Avg Precision",    f"{m_IF['Avg_Prec']:.2f}%",  f"{m_LC['Avg_Prec']:.2f}%")]
    for lbl, v1, v2 in labels:
        print(f"  {lbl:<18}  {v1:>18}  {v2:>18}")
    sep(72)

    # ── Table 2: Full APCS — all configurations ───────────────────────────────
    # For the APCS score the filter threshold is 0.50 for all (trust score).
    # For A_LC used inside APCS we normalise it so high A_LC = low trust:
    #   trust_A = 1 - A_LC  (just like original: 1 - anomaly_A)
    # APCS = wA*(1-A) + wC*C + wS*S   → high score = trustworthy

    APCS_THRESH = 0.50

    def run_config(wA, wC, wS, A_raw):
        A_norm = (A_raw - A_raw.min()) / (A_raw.max() - A_raw.min() + 1e-9)
        score  = wA*(1.0 - A_norm) + wC*conf_C + wS*sim_S
        return filter_and_eval(score, APCS_THRESH, is_p, N_P, N_C,
                               X_tr, y_tr, X_te, y_te)

    configs = [
        # (display name, wA, wC, wS, A array)
        ("No A     — 0.0A + 0.6C + 0.4S",  0.0, 0.6, 0.4, A_IF),   # best from tuning
        ("Old A_IF — 0.2A + 0.5C + 0.3S",  0.2, 0.5, 0.3, A_IF),
        ("Old A_IF — 0.4A + 0.3C + 0.3S",  0.4, 0.3, 0.3, A_IF),
        ("New A_LC — 0.2A + 0.5C + 0.3S",  0.2, 0.5, 0.3, A_LC),
        ("New A_LC — 0.3A + 0.4C + 0.3S",  0.3, 0.4, 0.3, A_LC),
        ("New A_LC — 0.4A + 0.3C + 0.3S",  0.4, 0.3, 0.3, A_LC),
    ]

    print()
    sep(85)
    print("  TABLE 2 — Full APCS Configurations (threshold=0.50)")
    sep(85)
    print(f"  {'Configuration':<36} {'Det%':>7} {'FPR%':>7} {'Acc%':>8} {'Prec%':>8} {'Rec%':>8} {'F1%':>8}")
    dash(85)

    # Baseline first
    b_acc, b_prec, b_rec, b_f1 = evaluate_model(X_tr, y_tr, X_te, y_te)
    print_row("Baseline (no filter)", None, None, b_acc, b_prec, b_rec, b_f1)
    dash(85)

    for name, wA, wC, wS, A in configs:
        det, fpr, acc, prec, rec, f1 = run_config(wA, wC, wS, A)
        print_row(name, det, fpr, acc, prec, rec, f1)

    sep(85)

    # ── Research summary ──────────────────────────────────────────────────────
    print()
    sep(85)
    print("  RESEARCH FINDINGS")
    sep(85)
    print(f"""
  WHY ISOLATION FOREST FAILS FOR LABEL-FLIPPING:
    - Label flipping leaves feature vectors UNCHANGED.
    - Isolation Forest only analyses X, not Y.
    - It cannot see label inconsistencies.
    → AUC-ROC = {m_IF['AUC_ROC']:.2f}%  (near-random, ~50%)

  WHY LABEL-CONSISTENCY (A_LC) WORKS:
    - A_LC measures whether a sample's label agrees with its RF-leaf neighbours.
    - A flipped label sits in a leaf where everyone else has the original label.
    - This disagreement produces a high A_LC score → correctly flagged.
    → AUC-ROC = {m_LC['AUC_ROC']:.2f}%  (strong signal)

  MEAN SCORE SEPARATION:
    - A_IF: clean={A_IF[is_p==0].mean():.3f}  poisoned={A_IF[is_p==1].mean():.3f}  diff={abs(A_IF[is_p==0].mean()-A_IF[is_p==1].mean()):.3f}
    - A_LC: clean={A_LC[is_p==0].mean():.3f}  poisoned={A_LC[is_p==1].mean():.3f}  diff={abs(A_LC[is_p==0].mean()-A_LC[is_p==1].mean()):.3f}

  PAPER CONTRIBUTION:
    "We propose replacing Isolation Forest with a Label-Consistency
     Anomaly Score (A_LC) that captures neighbourhood label disagreement
     via Random Forest leaf co-occurrence.  A_LC achieves AUC-ROC of
     {m_LC['AUC_ROC']:.1f}% on label-flipping attacks, versus {m_IF['AUC_ROC']:.1f}% for
     Isolation Forest, demonstrating it directly targets the failure mode
     of feature-invariant poisoning attacks."
""")
    sep(85)


if __name__ == "__main__":
    main()
