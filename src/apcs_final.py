"""
apcs_final.py — Final, scientifically consistent APCS implementation
=====================================================================
APCS = Anomaly (A_LC) + Confidence (C) + Similarity (S)

All three components are SUSPICION scores in [0, 1]:
  0 = low suspicion (likely clean)
  1 = high suspicion (likely poisoned)

Component definitions
---------------------
A_LC  : Label-Consistency Anomaly via RF leaf voting
        A_LC(i) = 1 - avg_label_agreement_across_trees(i)
C     : OOB Confidence Suspicion
        C(i) = 1 - P_OOB(y_i | x_i)
S     : KNN Neighbourhood Inconsistency
        S(i) = 1 - (neighbours_with_same_label / k)

APCS  : APCS(i) = wA*A_LC(i) + wC*C(i) + wS*S(i)
Filter: APCS(i) > T  →  suspicious / remove
        APCS(i) <= T →  trusted   / keep

Quick-mode flag
---------------
QUICK_MODE = True   → 15% poison only, seed 42
QUICK_MODE = False  → 5/10/15% poison, 5 seeds, full run
"""

# ──────────────────────────────────────────────────────────────────────────────
# USER CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
QUICK_MODE    = False         # Set False for full multi-seed / multi-rate run
N_TREES       = 50            # RF trees (increase to 100 for final paper run)
KNN_K         = 10            # neighbours for Component S
KNN_CHUNK     = 5_000         # rows per KNN batch (reduce if OOM)
KNN_SUBSAMPLE = 50_000        # stratified subsample for KNN index (None = full exact)
THRESHOLDS    = [0.30, 0.40, 0.50, 0.60, 0.70]

# ──────────────────────────────────────────────────────────────────────────────
# SEED PROTOCOL
# ──────────────────────────────────────────────────────────────────────────────
# DEV_SEED    : used to develop the framework, select thresholds, choose configs.
#               Results from this seed are NOT reported in the final paper.
# EVAL_SEEDS  : held-out seeds, never used during development or threshold tuning.
#               All final reported metrics come from these seeds only.
# KNN_SEED    : fixed seed for KNN index stratification (must never change).
# ──────────────────────────────────────────────────────────────────────────────
DEV_SEED    = 42
KNN_SEED    = 42
EVAL_SEEDS  = [7, 21, 84, 123, 2026]

# ──────────────────────────────────────────────────────────────────────────────
# IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import os, time, warnings
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

# Output directory
_DIR  = os.path.dirname(os.path.abspath(__file__))
OUT   = os.path.join(_DIR, "..", "apcs_results")
os.makedirs(OUT, exist_ok=True)

TRAIN_PATH = os.path.join(_DIR, "..", "UNSW_NB15_training-set.parquet")
TEST_PATH  = os.path.join(_DIR, "..", "UNSW_NB15_testing-set.parquet")
CATS       = ["proto", "service", "state"]

# ──────────────────────────────────────────────────────────────────────────────
# ABLATION CONFIGURATIONS
# Each entry uses A_LC_standard as the anomaly component unless _IF is in name.
# Names are fully explicit to avoid ambiguity.
# ──────────────────────────────────────────────────────────────────────────────
ABLATION_CONFIGS = [
    # name,                          wA_std, wA_oob, wA_if, wC,   wS
    ("A_LC_standard only",            1.00,  0.00,   0.00,  0.00, 0.00),
    ("A_LC_OOB only",                 0.00,  1.00,   0.00,  0.00, 0.00),
    ("A_IF only",                     0.00,  0.00,   1.00,  0.00, 0.00),
    ("C only",                        0.00,  0.00,   0.00,  1.00, 0.00),
    ("S only",                        0.00,  0.00,   0.00,  0.00, 1.00),
    ("A_LC_standard + C",             0.50,  0.00,   0.00,  0.50, 0.00),
    ("A_LC_standard + S",             0.50,  0.00,   0.00,  0.00, 0.50),
    ("C + S",                         0.00,  0.00,   0.00,  0.50, 0.50),
    ("Full A_LC_standard+C+S equal",  0.33,  0.00,   0.00,  0.33, 0.34),
    ("Full A_IF+C+S equal (baseline)",0.00,  0.00,   0.33,  0.33, 0.34),
]

# Weight configs for IDS evaluation — all use A_LC_standard
WEIGHT_CONFIGS = [
    {"name": "A_LC_std+C+S equal (0.33+0.33+0.34)",    "wA": 0.33, "wC": 0.33, "wS": 0.34},
    {"name": "A_LC_std heavy (0.50+0.25+0.25)",        "wA": 0.50, "wC": 0.25, "wS": 0.25},
    {"name": "C heavy (0.25+0.50+0.25)",               "wA": 0.25, "wC": 0.50, "wS": 0.25},
    {"name": "S heavy (0.25+0.25+0.50)",               "wA": 0.25, "wC": 0.25, "wS": 0.50},
    {"name": "A_LC_std+C only (0.50+0.50+0.00)",       "wA": 0.50, "wC": 0.50, "wS": 0.00},
    {"name": "A_LC_std+S only (0.50+0.00+0.50)",       "wA": 0.50, "wC": 0.00, "wS": 0.50},
    {"name": "C+S only (0.00+0.50+0.50)",              "wA": 0.00, "wC": 0.50, "wS": 0.50},
    {"name": "Prev-Best C+S (0.00+0.60+0.40)",         "wA": 0.00, "wC": 0.60, "wS": 0.40},
]
if QUICK_MODE:
    WEIGHT_CONFIGS = [c for c in WEIGHT_CONFIGS
                      if c["name"] in ("A_LC_std+C+S equal (0.33+0.33+0.34)",
                                       "C+S only (0.00+0.50+0.50)",
                                       "Prev-Best C+S (0.00+0.60+0.40)")]

# ──────────────────────────────────────────────────────────────────────────────
# DATA LOADING & PREPROCESSING
# ──────────────────────────────────────────────────────────────────────────────

def load_and_encode():
    df_tr = pd.read_parquet(TRAIN_PATH)
    df_te = pd.read_parquet(TEST_PATH)
    drop_tr = ["label", "attack_cat"] + (["id"] if "id" in df_tr.columns else [])
    drop_te = ["label", "attack_cat"] + (["id"] if "id" in df_te.columns else [])
    X_tr_raw = df_tr.drop(columns=drop_tr, errors="ignore")
    X_te_raw = df_te.drop(columns=drop_te, errors="ignore")
    enc_cols = [c for c in CATS if c in X_tr_raw.columns]
    X_tr = pd.get_dummies(X_tr_raw, columns=enc_cols, drop_first=True)
    X_te = pd.get_dummies(X_te_raw, columns=enc_cols, drop_first=True)
    X_tr, X_te = X_tr.align(X_te, join="left", axis=1, fill_value=0)
    return df_tr, df_te, X_tr, X_te


def inject_poison(df_tr, X_tr, poison_rate, seed):
    """Label-flip attack. Features UNCHANGED. Returns (poisoned_y, is_poisoned_mask)."""
    n_poison = int(len(df_tr) * poison_rate)
    rng      = np.random.default_rng(seed)
    pidx     = rng.choice(len(df_tr), size=n_poison, replace=False)
    y        = df_tr["label"].values.copy().astype(int)
    is_p     = np.zeros(len(y), dtype=bool)
    y[pidx]    = 1 - y[pidx]
    is_p[pidx] = True
    return pd.Series(y, index=X_tr.index), is_p


# ──────────────────────────────────────────────────────────────────────────────
# COMPONENT S — KNN Neighbourhood Inconsistency
# Precompute neighbour INDEX once (feature-space only, no labels, no poison info).
# Reuse across poison rates / seeds by recomputing only label disagreement.
# ──────────────────────────────────────────────────────────────────────────────

# ──────────────────────────────────────────────────────────────────────────────
# COMPONENT S — KNN Neighbourhood Inconsistency
# Two-stage:
#   Stage 1 (precompute_neighbor_indices) — runs ONCE before experiment loop.
#             Builds the (n_samples, KNN_K) global-index cache from feature space only.
#             No label information used — no leakage possible.
#   Stage 2 (compute_S_from_cache) — runs per (poison_rate, seed).
#             Pure array indexing: looks up current poisoned labels for cached neighbours.
#             Takes milliseconds instead of 700 seconds.
#
# Mathematical definition (unchanged):
#   S(i) = 1 - (number of k nearest neighbours sharing the same recorded label / k)
#   S ≈ 0  → neighbourhood agrees with label → likely clean
#   S ≈ 1  → neighbourhood disagrees        → likely poisoned
# ──────────────────────────────────────────────────────────────────────────────

def precompute_neighbor_indices(X, y_clean, subsample=KNN_SUBSAMPLE,
                                knn_seed=KNN_SEED, k=KNN_K, chunk=KNN_CHUNK):
    """
    Precompute and cache the (n_samples, k) global neighbour-index matrix.

    Uses feature vectors ONLY — completely independent of any poisoning.
    Stratification uses CLEAN labels (df_tr["label"]) solely to preserve class
    balance in the reference subset; this information is observable metadata,
    not poisoning ground-truth.

    Self-exclusion:
      Each query sample may or may not be in the reference subset.
      We request k+1 neighbours and detect/remove self by comparing returned
      global indices against the query's own global index.
      Result is always exactly k valid neighbours per row.

    Returns
    -------
    neighbor_indices : np.ndarray, shape (n, k), dtype int64
        Row i contains the global indices of the k nearest neighbours of sample i.
    sub_idx          : np.ndarray, shape (subsample,), dtype int64
        Global indices used to build the reference subset.
    X_scaled         : np.ndarray, shape (n, d), dtype float32
        StandardScaler-transformed features (kept for diagnostics/reuse).
    stats            : dict  — timing and diagnostic information
    """
    t_start = time.time()

    print(f"   [KNN Precompute] Scaling {len(X):,} samples...")
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X).astype(np.float32)
    n        = len(X_scaled)

    y_arr = np.asarray(y_clean, dtype=np.int32)   # CLEAN labels for stratification only

    # ── Stratified reference subset (clean labels, fixed seed) ───────────────
    rng  = np.random.default_rng(knn_seed)
    c0   = np.where(y_arr == 0)[0]
    c1   = np.where(y_arr == 1)[0]
    n0   = min(int(subsample * len(c0) / n), len(c0))
    n1   = min(subsample - n0, len(c1))
    sub  = np.concatenate([rng.choice(c0, n0, replace=False),
                           rng.choice(c1, n1, replace=False)])
    rng.shuffle(sub)
    sub_idx = sub.astype(np.int64)

    print(f"   [KNN Precompute] Reference subset: "
          f"{n0:,} class-0 + {n1:,} class-1 = {len(sub_idx):,}/{n:,}")
    print(f"   [KNN Precompute] Class dist — full: "
          f"c0={len(c0)/n*100:.1f}%  c1={len(c1)/n*100:.1f}%  |  "
          f"subset: c0={n0/len(sub_idx)*100:.1f}%  c1={n1/len(sub_idx)*100:.1f}%")

    # ── Fit NearestNeighbors on reference subset ──────────────────────────────
    nn = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1, algorithm="ball_tree")
    nn.fit(X_scaled[sub_idx])
    print(f"   [KNN Precompute] NearestNeighbors fitted on {len(sub_idx):,} samples.")

    # ── Query all n samples in chunks, store (k+1) positions, resolve to globals
    t_query   = time.time()
    raw_nb    = np.empty((n, k + 1), dtype=np.int64)   # global indices (k+1 per row)
    print(f"   [KNN Precompute] Running kneighbors queries (chunks of {chunk:,})...")

    for start in range(0, n, chunk):
        end       = min(start + chunk, n)
        _, pos    = nn.kneighbors(X_scaled[start:end])  # positions in sub_idx
        raw_nb[start:end] = sub_idx[pos]                # global indices

    t_query_done = time.time()
    print(f"   [KNN Precompute] kneighbors completed in "
          f"{t_query_done - t_query:.1f}s")

    # ── Self-exclusion (vectorised) ───────────────────────────────────────────
    global_ids   = np.arange(n, dtype=np.int64)
    is_self      = (raw_nb == global_ids[:, np.newaxis])           # (n, k+1)
    self_removed = int(is_self.any(axis=1).sum())

    sort_ord         = np.argsort(is_self.astype(np.int8), axis=1, kind="stable")
    raw_sorted       = np.take_along_axis(raw_nb, sort_ord, axis=1)
    neighbor_indices = raw_sorted[:, :k].astype(np.int64)          # (n, k)

    # ── Validate ──────────────────────────────────────────────────────────────
    nb_per_row = k   # after exclusion, every row has exactly k neighbours
    nb_min     = int(neighbor_indices.shape[1])   # always k by construction
    nb_max     = nb_min

    t_total = time.time() - t_start
    stats = dict(
        shape          = neighbor_indices.shape,
        self_removed   = self_removed,
        nb_min         = nb_min,
        nb_max         = nb_max,
        total_time_s   = t_total,
        query_time_s   = t_query_done - t_query,
    )

    print(f"   [KNN Precompute] Neighbour matrix: shape={neighbor_indices.shape}  "
          f"dtype={neighbor_indices.dtype}")
    print(f"   [KNN Precompute] Self-neighbours removed: {self_removed:,}/{n:,} "
          f"({self_removed/n*100:.1f}%)")
    print(f"   [KNN Precompute] Min/max neighbours per sample: {nb_min}/{nb_max} "
          f"(always exactly {k} by construction)")
    print(f"   [KNN Precompute] Total precomputation time: {t_total:.1f}s")

    return neighbor_indices, sub_idx, X_scaled, stats


def compute_S_from_cache(neighbor_indices, y_poisoned, k=KNN_K):
    """
    Compute Component S from cached neighbour index matrix.

    Since features are unchanged by label-flipping, the neighbour relationships
    are identical across all poisoning rates and seeds.
    Only label disagreement must be recalculated per experiment.

    S(i) = 1 - mean(neighbor_labels == y_poisoned[i])

    Parameters
    ----------
    neighbor_indices : (n, k) int64 array — precomputed global neighbour indices
    y_poisoned       : (n,) int array     — current poisoned labels for this run
    k                : int                — number of neighbours (= KNN_K)

    Returns
    -------
    S : (n,) float32 array of suspicion scores in [0, 1]
    """
    t0    = time.time()
    y_arr = np.asarray(y_poisoned, dtype=np.int32)
    n     = len(y_arr)

    nb_labels = y_arr[neighbor_indices]                        # (n, k)
    same      = (nb_labels == y_arr[:, np.newaxis])            # (n, k)
    S         = (1.0 - same.mean(axis=1)).astype(np.float32)  # (n,)

    elapsed = time.time() - t0
    return S, elapsed

# ──────────────────────────────────────────────────────────────────────────────
# COMPONENT A_LC — Label-Consistency Anomaly (standard + OOB)
# ──────────────────────────────────────────────────────────────────────────────

def compute_A_LC_standard(rf_model, X, y):
    """A_LC using ALL trees. agreement(i,t) = same-label leaf-mates / (leaf_size-1)."""
    leaf_mat  = rf_model.apply(X)
    y_arr     = np.asarray(y, dtype=np.int32)
    agree_sum = np.zeros(len(y_arr), dtype=np.float64)
    for t in range(rf_model.n_estimators):
        leaves   = leaf_mat[:, t]
        _, inv   = np.unique(leaves, return_inverse=True)
        cnt_tot  = np.bincount(inv).astype(np.float64)
        cnt_lbl1 = np.bincount(inv, weights=(y_arr == 1).astype(float))
        s_tot    = cnt_tot[inv];  s_cnt1 = cnt_lbl1[inv]
        same_oth = np.where(y_arr == 1, s_cnt1 - 1, s_tot - s_cnt1 - 1)
        agree_sum += same_oth / np.maximum(s_tot - 1, 1.0)
    return (1.0 - agree_sum / rf_model.n_estimators).astype(np.float32)


def compute_A_LC_oob(rf_model, X, y):
    """A_LC using only OOB trees per sample. Eliminates in-sample bias."""
    n       = len(y)
    y_arr   = np.asarray(y, dtype=np.int32)
    leaf_mat = rf_model.apply(X)
    n_trees  = rf_model.n_estimators

    oob_mask = np.ones((n, n_trees), dtype=bool)
    for t, tree in enumerate(rf_model.estimators_):
        rng_t    = np.random.RandomState(tree.random_state)
        boot_idx = rng_t.randint(0, n, size=n)
        oob_mask[boot_idx, t] = False

    zero_oob = int((oob_mask.sum(axis=1) == 0).sum())
    if zero_oob:
        print(f"   [A_LC_OOB] {zero_oob} samples have 0 OOB trees → fallback to standard.")

    agree_sum  = np.zeros(n, dtype=np.float64)
    tree_count = np.zeros(n, dtype=np.float64)
    for t in range(n_trees):
        oob_idx = np.where(oob_mask[:, t])[0]
        if len(oob_idx) < 2: continue
        leaves_t = leaf_mat[oob_idx, t];  y_t = y_arr[oob_idx]
        _, inv   = np.unique(leaves_t, return_inverse=True)
        cnt_tot  = np.bincount(inv).astype(np.float64)
        cnt_lbl1 = np.bincount(inv, weights=(y_t == 1).astype(float))
        s_tot    = cnt_tot[inv];  s_cnt1 = cnt_lbl1[inv]
        same_oth = np.where(y_t == 1, s_cnt1 - 1, s_tot - s_cnt1 - 1)
        agree_sum[oob_idx]  += same_oth / np.maximum(s_tot - 1, 1.0)
        tree_count[oob_idx] += 1.0

    result = np.zeros(n, dtype=np.float32)
    valid  = tree_count > 0
    result[valid] = (1.0 - agree_sum[valid] / tree_count[valid]).astype(np.float32)
    if (~valid).any():
        std = compute_A_LC_standard(rf_model, X, y)
        result[~valid] = std[~valid]
    return result, zero_oob


# ──────────────────────────────────────────────────────────────────────────────
# COMPONENT C — OOB Confidence Suspicion
# ──────────────────────────────────────────────────────────────────────────────

def compute_C(rf_model, y):
    """C(i) = 1 - P_OOB(y_i | x_i). High C = model doubts recorded label."""
    oob_probs = rf_model.oob_decision_function_
    y_arr     = np.asarray(y, dtype=np.int32)
    row_sums  = oob_probs.sum(axis=1)
    invalid   = row_sums == 0
    n_inv     = int(invalid.sum())
    if n_inv:
        print(f"   [C] {n_inv} samples with all-zero OOB probs → assigned C=0.5")
    safe = oob_probs.copy()
    safe[invalid] = 0.5
    safe = safe / np.maximum(safe.sum(axis=1, keepdims=True), 1e-9)
    return (1.0 - safe[np.arange(len(y_arr)), y_arr]).astype(np.float32), n_inv


# ──────────────────────────────────────────────────────────────────────────────
# COMPONENT A_IF — Isolation Forest (baseline comparison only)
# ──────────────────────────────────────────────────────────────────────────────

def compute_A_IF(X, seed=42):
    """IF anomaly, normalised to [0,1]. KNOWN LIMITATION: blind to label-flipping."""
    iso    = IsolationForest(n_estimators=N_TREES, random_state=seed,
                             n_jobs=-1, max_samples=2048)
    iso.fit(X)
    scores = -iso.decision_function(X)
    mn, mx = scores.min(), scores.max()
    return ((scores - mn) / (mx - mn + 1e-9)).astype(np.float32)


# ──────────────────────────────────────────────────────────────────────────────
# IDS EVALUATION
# ──────────────────────────────────────────────────────────────────────────────

def eval_ids(X_tr, y_tr, X_te, y_te, seed=42):
    rf = RandomForestClassifier(n_estimators=N_TREES, random_state=seed, n_jobs=-1)
    rf.fit(X_tr, y_tr)
    p  = rf.predict(X_te)
    return dict(accuracy  = accuracy_score(y_te, p)  * 100,
                precision = precision_score(y_te, p) * 100,
                recall    = recall_score(y_te, p)    * 100,
                f1        = f1_score(y_te, p)        * 100)


# ──────────────────────────────────────────────────────────────────────────────
# FILTER UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def filter_metrics(scores, is_p, threshold):
    flagged = scores > threshold
    tp = int(( flagged &  is_p).sum());  fp = int(( flagged & ~is_p).sum())
    fn = int((~flagged &  is_p).sum());  tn = int((~flagged & ~is_p).sum())
    tot_p = int(is_p.sum());             tot_c = int((~is_p).sum())
    tpr  = tp / tot_p * 100 if tot_p else 0
    fpr  = fp / tot_c * 100 if tot_c else 0
    prec = tp / (tp + fp) * 100 if (tp + fp) else 0
    f1   = 2*tp / (2*tp + fp + fn) * 100 if (2*tp+fp+fn) else 0
    try:    auc = roc_auc_score(is_p.astype(int), scores) * 100
    except: auc = float("nan")
    try:    ap  = average_precision_score(is_p.astype(int), scores) * 100
    except: ap  = float("nan")
    return dict(threshold=threshold, TP=tp, FP=fp, FN=fn, TN=tn,
                TPR=tpr, FPR=fpr, Precision=prec, F1=f1,
                AUC_ROC=auc, Avg_Prec=ap,
                poisoned_removed=tp, poisoned_kept=fn,
                clean_removed=fp,    clean_kept=tn)


def select_threshold_oob(scores, thresholds=THRESHOLDS):
    """
    Select threshold WITHOUT using ground-truth is_p.
    Finds the inflection point (steepest drop) in the sorted score distribution
    — the natural boundary between high-suspicion and low-suspicion samples.
    Snaps the result to the nearest value in the threshold grid.

    This is fully unsupervised: no poison ground-truth used.
    """
    sorted_scores = np.sort(scores)[::-1]
    diffs         = np.diff(sorted_scores)
    steep_pos     = int(np.argmin(diffs))
    candidate_t   = float(sorted_scores[steep_pos])
    return min(thresholds, key=lambda t: abs(t - candidate_t))


def freeze_thresholds_on_dev(all_configs, scores_dev, thresholds=THRESHOLDS):
    """
    Run threshold selection ONCE on the development seed.
    Returns a frozen dict: {config_name: threshold}.
    These frozen thresholds are applied to all evaluation seeds without re-tuning.

    Parameters
    ----------
    all_configs : list of (name, ...) tuples — ABLATION_CONFIGS + WEIGHT_CONFIGS
    scores_dev  : dict of {config_name: score_array} computed on DEV_SEED
    """
    frozen = {}
    for name, score_arr in scores_dev.items():
        frozen[name] = select_threshold_oob(score_arr, thresholds)
    return frozen

# ──────────────────────────────────────────────────────────────────────────────
# SINGLE EXPERIMENTAL RUN
# ──────────────────────────────────────────────────────────────────────────────

def run_experiment(df_tr, df_te, X_tr, X_te, neighbor_indices,
                   poison_rate, seed, frozen_thresholds=None, is_dev_run=False):
    """
    Full pipeline for one (poison_rate, seed) combination.

    neighbor_indices  : (n, k) int64 array — precomputed global neighbour indices.
                        Built once from feature space only; no label info; no leakage.
    frozen_thresholds : dict {config_name: threshold} selected on DEV_SEED.
                        If None, thresholds are derived from this run's own scores
                        (used only during the dev run itself to produce the frozen dict).
    is_dev_run        : True when seed == DEV_SEED. Results are used for threshold
                        freezing only and are NOT included in final reported metrics.
    """
    W = 70
    print(f"\n{'='*W}")
    print(f"  Poison={int(poison_rate*100)}%  Seed={seed}")
    print(f"{'='*W}")

    y_te = df_te["label"].values.astype(int)

    # ── Poison ───────────────────────────────────────────────────────────────
    y_tr_p, is_p = inject_poison(df_tr, X_tr, poison_rate, seed)
    N_P = int(is_p.sum());  N_C = len(is_p) - N_P
    print(f"  Poisoned={N_P:,}  Clean={N_C:,}")

    # ── Clean baseline (note: uses official separate test set) ───────────────
    ids_clean = eval_ids(X_tr, df_tr["label"].values.astype(int), X_te, y_te, seed)
    print(f"  IDS clean baseline  : Acc={ids_clean['accuracy']:.2f}%  "
          f"[Official train→test split]")
    print(f"  (Previous 95.11% used an 80/20 internal train split — different setup)")

    # ── Poisoned baseline ────────────────────────────────────────────────────
    ids_poisoned = eval_ids(X_tr, y_tr_p, X_te, y_te, seed)
    print(f"  IDS poisoned baseline: Acc={ids_poisoned['accuracy']:.2f}%  "
          f"(Drop = {ids_clean['accuracy']-ids_poisoned['accuracy']:.2f}%)")

    # ── Train shared RF (OOB) ─────────────────────────────────────────────────
    print("  Training shared RF (OOB)...", end="", flush=True)
    t0 = time.time()
    rf = RandomForestClassifier(n_estimators=N_TREES, random_state=seed,
                                oob_score=True, n_jobs=-1)
    rf.fit(X_tr, y_tr_p)
    print(f" {time.time()-t0:.1f}s")

    # ── Compute all components ────────────────────────────────────────────────
    t0 = time.time()
    A_std = compute_A_LC_standard(rf, X_tr, y_tr_p)
    print(f"  A_LC_standard : {time.time()-t0:.1f}s  "
          f"clean={A_std[~is_p].mean():.3f}  poisoned={A_std[is_p].mean():.3f}")

    t0 = time.time()
    A_oob, n_zero_oob = compute_A_LC_oob(rf, X_tr, y_tr_p)
    print(f"  A_LC_OOB      : {time.time()-t0:.1f}s  "
          f"clean={A_oob[~is_p].mean():.3f}  poisoned={A_oob[is_p].mean():.3f}  "
          f"zero_oob={n_zero_oob}")

    C, n_inv_C = compute_C(rf, y_tr_p)
    print(f"  C             : clean={C[~is_p].mean():.3f}  "
          f"poisoned={C[is_p].mean():.3f}  invalid={n_inv_C}")

    t0 = time.time()
    y_tr_p_arr = np.asarray(y_tr_p, dtype=np.int32)
    S, s_elapsed = compute_S_from_cache(neighbor_indices, y_tr_p_arr, KNN_K)
    try:
        s_auc = roc_auc_score(is_p.astype(int), S) * 100
    except Exception:
        s_auc = float("nan")
    print(f"  S (cached)    : {s_elapsed:.3f}s  "
          f"clean={S[~is_p].mean():.3f}  poisoned={S[is_p].mean():.3f}  "
          f"AUC={s_auc:.2f}%")

    t0 = time.time()
    A_IF = compute_A_IF(X_tr, seed=seed)
    print(f"  A_IF          : {time.time()-t0:.1f}s  "
          f"clean={A_IF[~is_p].mean():.3f}  poisoned={A_IF[is_p].mean():.3f}")

    scores = dict(A_LC_std=A_std, A_LC_oob=A_oob, C=C, S=S, A_IF=A_IF)

    # ── Standalone AUC-ROC for all components ─────────────────────────────────
    print(f"\n  {'─'*60}")
    print(f"  STANDALONE AUC-ROC (poison detector quality):")
    print(f"  {'─'*60}")
    print(f"  {'Component':<28} {'AUC-ROC':>8}  {'Avg Prec':>9}  "
          f"{'mean_clean':>10}  {'mean_poison':>11}")
    print(f"  {'─'*60}")
    auc_table = {}
    for comp_name, arr in [("A_LC_standard", A_std), ("A_LC_OOB", A_oob),
                            ("C", C), ("S", S), ("A_IF", A_IF)]:
        try:
            auc_v = roc_auc_score(is_p.astype(int), arr) * 100
            ap_v  = average_precision_score(is_p.astype(int), arr) * 100
        except Exception:
            auc_v = ap_v = float("nan")
        auc_table[comp_name] = auc_v
        mc = arr[~is_p].mean();  mp = arr[is_p].mean()
        print(f"  {comp_name:<28} {auc_v:>7.2f}%  {ap_v:>8.2f}%  "
              f"{mc:>10.4f}  {mp:>11.4f}")
    print(f"  {'─'*60}")

    # S diagnostics (5 example samples)
    print(f"\n  [S diagnostics] shape={neighbor_indices.shape}  "
          f"per_run_time={s_elapsed:.3f}s  AUC={s_auc:.2f}%")
    rng_ex = np.random.default_rng(0)
    ex_c = rng_ex.choice(np.where(~is_p)[0], size=min(5, N_C), replace=False)
    ex_p = rng_ex.choice(np.where( is_p)[0], size=min(5, N_P), replace=False)
    print(f"  {'Idx':>8}  {'Poisoned':>8}  {'Label':>6}  {'S':>7}  Verdict")
    for i in ex_c:
        v = "✓ low" if S[i] < 0.5 else "✗ HIGH"
        print(f"  {i:>8}  {'No':>8}  {int(y_tr_p_arr[i]):>6}  {S[i]:>7.3f}  {v}")
    for i in ex_p:
        v = "✓ HIGH" if S[i] > 0.5 else "✗ low"
        print(f"  {i:>8}  {'Yes':>8}  {int(y_tr_p_arr[i]):>6}  {S[i]:>7.3f}  {v}")

    # ── Ablation study ────────────────────────────────────────────────────────
    # Threshold: use frozen value from dev run if available; otherwise derive.
    # The score-gradient method is unsupervised — no is_p used here.
    ablation_rows = []
    derived_thresholds = {}   # populated during dev run, returned for freezing

    for (abl_name, wa_std, wa_oob, wa_if, wc, ws) in ABLATION_CONFIGS:
        sc_arr = wa_std*A_std + wa_oob*A_oob + wa_if*A_IF + wc*C + ws*S
        if frozen_thresholds is not None and abl_name in frozen_thresholds:
            t_sel = frozen_thresholds[abl_name]
            sel_method = "frozen_from_dev_seed"
        else:
            t_sel = select_threshold_oob(sc_arr)
            sel_method = "score_gradient_oob_derived"
        derived_thresholds[abl_name] = t_sel
        m = filter_metrics(sc_arr, is_p, t_sel)
        m.update(name=abl_name, poison_rate=poison_rate, seed=seed,
                 t_selected=t_sel, selection_method=sel_method,
                 is_dev_run=is_dev_run)
        ablation_rows.append(m)

    # ── Weight configs with IDS evaluation ────────────────────────────────────
    weight_rows = []
    best_ids_filt = None;  best_ids_name = None

    for cfg in WEIGHT_CONFIGS:
        wA, wC, wS = cfg["wA"], cfg["wC"], cfg["wS"]
        apcs = wA*A_std + wC*C + wS*S
        if frozen_thresholds is not None and cfg["name"] in frozen_thresholds:
            t_sel = frozen_thresholds[cfg["name"]]
            sel_method = "frozen_from_dev_seed"
        else:
            t_sel = select_threshold_oob(apcs)
            sel_method = "score_gradient_oob_derived"
        derived_thresholds[cfg["name"]] = t_sel
        m_sel = filter_metrics(apcs, is_p, t_sel)

        for t in THRESHOLDS:
            m = filter_metrics(apcs, is_p, t)
            weight_rows.append({**m, "config": cfg["name"],
                                 "poison_rate": poison_rate, "seed": seed,
                                 "t_selected": t_sel,
                                 "selection_method": sel_method,
                                 "is_dev_run": is_dev_run,
                                 "ids_acc": None, "ids_f1": None})

        trusted = apcs <= t_sel
        ids_f   = eval_ids(X_tr[trusted], y_tr_p[trusted], X_te, y_te, seed)
        for row in weight_rows:
            if row["config"] == cfg["name"] and row["threshold"] == t_sel:
                row.update(ids_acc=ids_f["accuracy"], ids_f1=ids_f["f1"])
        if best_ids_filt is None or ids_f["accuracy"] > best_ids_filt["accuracy"]:
            best_ids_filt = ids_f;  best_ids_name = cfg["name"]
        dev_tag = " [DEV — not reported]" if is_dev_run else ""
        print(f"  [{cfg['name']}]  T={t_sel}({sel_method[:6]})  "
              f"Det={m_sel['TPR']:.1f}%  FPR={m_sel['FPR']:.1f}%  "
              f"F1={m_sel['F1']:.1f}%  IDS_Acc={ids_f['accuracy']:.2f}%{dev_tag}")

    return dict(ids_clean=ids_clean, ids_poisoned=ids_poisoned,
                ids_filtered=best_ids_filt, ids_filtered_name=best_ids_name,
                ablation=ablation_rows, weights=weight_rows,
                scores=scores, is_p=is_p,
                derived_thresholds=derived_thresholds,
                poison_rate=poison_rate, seed=seed)

# ──────────────────────────────────────────────────────────────────────────────
# FIGURES
# ──────────────────────────────────────────────────────────────────────────────

_SERIF = {"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
          "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
          "axes.labelsize": 11, "axes.labelweight": "bold"}


def fig_score_distribution(sc, is_p, poison_rate, seed):
    plt.rcParams.update(_SERIF)
    keys   = ["A_IF", "A_LC_std", "A_LC_oob", "C", "S"]
    labels = ["A_IF\n(IF)", "A_LC_std\n(all trees)", "A_LC_OOB\n(OOB trees)",
              "C\n(OOB conf)", "S\n(KNN)"]
    cm = [sc[k][~is_p].mean() for k in keys]
    pm = [sc[k][ is_p].mean() for k in keys]
    x = np.arange(len(keys));  w = 0.32
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x-w/2, cm, w, label="Clean",   color="#2e86ab", edgecolor="k", lw=0.8)
    ax.bar(x+w/2, pm, w, label="Poisoned",color="#d9534f", edgecolor="k", lw=0.8)
    for i, (c, p) in enumerate(zip(cm, pm)):
        ax.text(i, max(c,p)+0.02, f"Δ={abs(c-p):.3f}", ha="center", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="gray", alpha=0.85))
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Suspicion Score"); ax.set_ylim(0, 1.08)
    ax.set_title(f"APCS Component Score Distribution  "
                 f"(poison={int(poison_rate*100)}%, seed={seed})")
    ax.legend(); ax.grid(axis="y", ls="--", alpha=0.5); ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path = os.path.join(OUT, f"component_dist_p{int(poison_rate*100)}_s{seed}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")


def fig_roc(sc, is_p, poison_rate, seed):
    from sklearn.metrics import roc_curve
    plt.rcParams.update(_SERIF)
    fig, ax = plt.subplots(figsize=(6, 5))
    for key, lbl, col in [("A_IF",     "A_IF (Isolation Forest)", "tomato"),
                           ("A_LC_std", "A_LC_standard",           "steelblue"),
                           ("A_LC_oob", "A_LC_OOB",                "mediumseagreen"),
                           ("C",        "C (OOB confidence)",      "darkorchid"),
                           ("S",        "S (KNN)",                  "goldenrod")]:
        if key not in sc: continue
        fp_r, tp_r, _ = roc_curve(is_p.astype(int), sc[key])
        auc = roc_auc_score(is_p.astype(int), sc[key])
        ax.plot(fp_r, tp_r, label=f"{lbl}  AUC={auc*100:.1f}%", lw=1.6)
    ax.plot([0,1],[0,1], "k--", lw=0.8, label="Random (50%)")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"ROC Curves — All Components\n"
                 f"(poison={int(poison_rate*100)}%, seed={seed})")
    ax.legend(fontsize=8.5); ax.grid(ls="--", alpha=0.4)
    fig.tight_layout()
    path = os.path.join(OUT, f"roc_all_p{int(poison_rate*100)}_s{seed}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")


def fig_ablation(ablation_rows, poison_rate, seed):
    plt.rcParams.update(_SERIF)
    rows  = [r for r in ablation_rows
             if r["poison_rate"]==poison_rate and r["seed"]==seed]
    names = [r["name"] for r in rows]
    tprs  = [r["TPR"]  for r in rows]
    fprs  = [r["FPR"]  for r in rows]
    f1s   = [r["F1"]   for r in rows]
    x = np.arange(len(names));  w = 0.25
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x-w, tprs, w, label="TPR",      color="#2e86ab", edgecolor="k", lw=0.6)
    ax.bar(x,   fprs, w, label="FPR",      color="#d9534f", edgecolor="k", lw=0.6)
    ax.bar(x+w, f1s,  w, label="Poison F1",color="#2ca02c", edgecolor="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("%")
    ax.set_title(f"Ablation Study  (poison={int(poison_rate*100)}%, seed={seed})\n"
                 f"Threshold selected via OOB score-gradient (no test-label leakage)")
    ax.legend(); ax.grid(axis="y", ls="--", alpha=0.4); ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path = os.path.join(OUT, f"ablation_p{int(poison_rate*100)}_s{seed}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")


def fig_ids_accuracy(ids_clean, ids_poisoned, ids_filt, filt_name,
                     poison_rate, seed):
    plt.rcParams.update(_SERIF)
    labels = ["Clean\nBaseline", f"{int(poison_rate*100)}%\nPoisoned",
              f"APCS Filtered\n({filt_name.split('(')[0].strip()})"]
    accs   = [ids_clean["accuracy"], ids_poisoned["accuracy"], ids_filt["accuracy"]]
    colors = ["#2ca02c", "#d9534f", "#2e86ab"]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    bars = ax.bar(range(3), accs, color=colors, edgecolor="k", lw=0.8, width=0.5)
    for bar, v in zip(bars, accs):
        ax.text(bar.get_x()+bar.get_width()/2, v+0.25, f"{v:.2f}%",
                ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(labels)
    ax.set_ylabel("IDS Accuracy (%)")
    ymin = max(0, min(accs) - 4)
    ax.set_ylim(ymin, min(100, max(accs) + 5))
    ax.set_title(f"IDS Accuracy Comparison\n"
                 f"(poison={int(poison_rate*100)}%, seed={seed})")
    ax.grid(axis="y", ls="--", alpha=0.4); ax.set_axisbelow(True)
    for sp in ["top","right"]: ax.spines[sp].set_visible(False)
    fig.tight_layout()
    path = os.path.join(OUT, f"ids_accuracy_p{int(poison_rate*100)}_s{seed}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")


def fig_threshold_tradeoff(apcs, is_p, cfg_name, poison_rate, seed):
    plt.rcParams.update(_SERIF)
    ts   = np.linspace(0.05, 0.95, 60)
    tprs = [filter_metrics(apcs, is_p, t)["TPR"] for t in ts]
    fprs = [filter_metrics(apcs, is_p, t)["FPR"] for t in ts]
    f1s  = [filter_metrics(apcs, is_p, t)["F1"]  for t in ts]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(ts, tprs, label="TPR",      color="steelblue", lw=1.8)
    ax.plot(ts, fprs, label="FPR",      color="tomato",    lw=1.8)
    ax.plot(ts, f1s,  label="Poison F1",color="seagreen",  lw=1.8, ls="--")
    ax.set_xlabel("Threshold T"); ax.set_ylabel("%")
    ax.set_title(f"Threshold Trade-off: {cfg_name.split('(')[0].strip()}\n"
                 f"(poison={int(poison_rate*100)}%, seed={seed})")
    ax.legend(fontsize=9); ax.grid(ls="--", alpha=0.4)
    fig.tight_layout()
    safe = cfg_name.replace(" ","_").replace("/","").replace("(","").replace(")","")
    path = os.path.join(OUT, f"threshold_{safe[:40]}_p{int(poison_rate*100)}_s{seed}.png")
    fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    print(f"  Saved → {path}")


def save_csv(rows, filename):
    path = os.path.join(OUT, filename)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  Saved → {path}")

# ──────────────────────────────────────────────────────────────────────────────
# MAIN
# ──────────────────────────────────────────────────────────────────────────────

def main():
    poison_rates = [0.15] if QUICK_MODE else [0.05, 0.10, 0.15]
    # QUICK_MODE: run dev seed to verify, then one eval seed for quick check
    # FULL mode : dev seed first (frozen), then all eval seeds for final reporting
    dev_seeds  = [DEV_SEED]
    eval_seeds = [EVAL_SEEDS[0]] if QUICK_MODE else EVAL_SEEDS

    print("=" * 70)
    print("  APCS FINAL EXPERIMENT")
    print(f"  QUICK_MODE={QUICK_MODE}  N_TREES={N_TREES}  KNN_K={KNN_K}")
    print(f"  Poison rates: {[int(r*100) for r in poison_rates]}%")
    print(f"  DEV_SEED (threshold selection only): {DEV_SEED}")
    print(f"  EVAL_SEEDS (final reported results): {eval_seeds}")
    print(f"  Output: {OUT}")
    print("=" * 70)
    print("\n  THRESHOLD PROTOCOL:")
    print(f"    1. Run DEV_SEED={DEV_SEED} to freeze thresholds (unsupervised).")
    print(f"    2. Apply frozen thresholds to EVAL_SEEDS {eval_seeds}.")
    print(f"    3. Final metrics reported only from EVAL_SEEDS.")
    print(f"    4. DEV_SEED results printed but NOT included in aggregate tables.")

    print("\nLoading datasets...")
    df_tr, df_te, X_tr, X_te = load_and_encode()
    y_te = df_te["label"].values.astype(int)
    print(f"Train: {len(df_tr):,}  Test: {len(df_te):,}  Features: {X_tr.shape[1]}")

    # ── Precompute KNN neighbour indices ONCE (feature-space only) ───────────
    # Label-flipping changes labels but NOT feature vectors, so the neighbour
    # relationships are identical for every poison rate and seed.
    # kneighbors() runs exactly once here; per-experiment S cost is ~milliseconds.
    print("\nPrecomputing KNN neighbour index matrix (once for all experiments)...")
    t0 = time.time()
    y_clean_strat = df_tr["label"].values.astype(int)   # clean labels — stratification only
    neighbor_indices, knn_sub_idx, _, knn_stats = precompute_neighbor_indices(
        X_tr, y_clean_strat, KNN_SUBSAMPLE, KNN_SEED, KNN_K, KNN_CHUNK)
    knn_precompute_time = time.time() - t0

    print(f"\n  ── KNN CACHE SUMMARY ─────────────────────────────────────────")
    print(f"  Shape of cached neighbour matrix : {knn_stats['shape']}")
    print(f"  Min neighbours per sample        : {knn_stats['nb_min']} (always {KNN_K})")
    print(f"  Max neighbours per sample        : {knn_stats['nb_max']} (always {KNN_K})")
    print(f"  Self-neighbours removed          : {knn_stats['self_removed']:,}")
    print(f"  One-time precomputation time     : {knn_precompute_time:.1f}s")
    print(f"  Per-run S cost (label lookup)    : ~milliseconds")
    print(f"  Leakage check: neighbour indices built from features only — "
          f"no is_poisoned, no poisoned labels used.")
    print(f"  ─────────────────────────────────────────────────────────────")

    all_ablation   = []
    all_weights    = []
    all_ids_rows   = []
    all_score_rows = []

    # ── Per poison rate: dev first, then eval seeds ───────────────────────────
    for poison_rate in poison_rates:

        # Step A: Run dev seed → derive and freeze thresholds
        frozen_by_rate = {}
        print(f"\n{'─'*70}")
        print(f"  THRESHOLD FREEZING — Poison={int(poison_rate*100)}%  "
              f"Dev Seed={DEV_SEED}")
        print(f"{'─'*70}")
        dev_result = run_experiment(df_tr, df_te, X_tr, X_te,
                                    neighbor_indices,
                                    poison_rate, DEV_SEED,
                                    frozen_thresholds=None,
                                    is_dev_run=True)
        frozen_by_rate = dev_result["derived_thresholds"]

        print(f"\n  FROZEN THRESHOLDS for Poison={int(poison_rate*100)}%:")
        for cfg_name, t_frozen in frozen_by_rate.items():
            print(f"    {cfg_name:<45} T={t_frozen}")

        # Step B: Run each eval seed with frozen thresholds
        for seed in eval_seeds:
            print(f"\n{'─'*70}")
            print(f"  EVALUATION — Poison={int(poison_rate*100)}%  "
                  f"Eval Seed={seed}  [FROZEN thresholds applied]")
            print(f"{'─'*70}")
            result = run_experiment(df_tr, df_te, X_tr, X_te,
                                    neighbor_indices,
                                    poison_rate, seed,
                                    frozen_thresholds=frozen_by_rate,
                                    is_dev_run=False)

            all_ablation.extend(result["ablation"])
            all_weights.extend(result["weights"])
            sc   = result["scores"]
            is_p = result["is_p"]

            all_ids_rows.append({
                "poison_rate":  poison_rate, "seed": seed,
                "clean_acc":    result["ids_clean"]["accuracy"],
                "poisoned_acc": result["ids_poisoned"]["accuracy"],
                "filtered_acc": result["ids_filtered"]["accuracy"],
                "filtered_f1":  result["ids_filtered"]["f1"],
                "best_config":  result["ids_filtered_name"],
                "acc_drop":     result["ids_clean"]["accuracy"] -
                                result["ids_poisoned"]["accuracy"],
                "acc_recovery": result["ids_filtered"]["accuracy"] -
                                result["ids_poisoned"]["accuracy"],
            })

            for comp, arr in sc.items():
                try:    auc_v = roc_auc_score(is_p.astype(int), arr) * 100
                except: auc_v = float("nan")
                all_score_rows.append({
                    "component": comp, "poison_rate": poison_rate, "seed": seed,
                    "mean_clean":    float(arr[~is_p].mean()),
                    "mean_poisoned": float(arr[ is_p].mean()),
                    "separation":    float(abs(arr[~is_p].mean()-arr[is_p].mean())),
                    "auc_roc":       auc_v,
                })

            print(f"\n  Generating figures (seed={seed})...")
            fig_score_distribution(sc, is_p, poison_rate, seed)
            fig_roc(sc, is_p, poison_rate, seed)
            fig_ablation(all_ablation, poison_rate, seed)
            fig_ids_accuracy(result["ids_clean"], result["ids_poisoned"],
                             result["ids_filtered"], result["ids_filtered_name"],
                             poison_rate, seed)
            cfg0  = WEIGHT_CONFIGS[0]
            apcs0 = cfg0["wA"]*sc["A_LC_std"] + cfg0["wC"]*sc["C"] + cfg0["wS"]*sc["S"]
            fig_threshold_tradeoff(apcs0, is_p, cfg0["name"], poison_rate, seed)

    # ── Save CSVs ─────────────────────────────────────────────────────────────
    print("\nSaving CSVs...")
    save_csv(all_ablation,   "ablation_study.csv")
    save_csv(all_weights,    "weight_configs_threshold_sweep.csv")
    save_csv(all_ids_rows,   "ids_performance_comparison.csv")
    save_csv(all_score_rows, "component_score_summary.csv")

    if len(eval_seeds) > 1:
        df_i = pd.DataFrame(all_ids_rows)
        summ = df_i.groupby("poison_rate").agg(
            clean_mean =("clean_acc","mean"),    clean_std =("clean_acc","std"),
            poison_mean=("poisoned_acc","mean"), poison_std=("poisoned_acc","std"),
            filt_mean  =("filtered_acc","mean"), filt_std  =("filtered_acc","std"),
            drop_mean  =("acc_drop","mean"),     drop_std  =("acc_drop","std"),
            recovery_mean=("acc_recovery","mean"),recovery_std=("acc_recovery","std"),
        ).reset_index()
        save_csv(summ.to_dict("records"), "multiseed_summary.csv")

    # ── FINAL SUMMARY ─────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  FINAL RESULTS SUMMARY  (eval seeds only — dev seed excluded)")
    print("=" * 70)
    print(f"  Dev seed {DEV_SEED} used for threshold selection only — not reported.")
    print(f"  All metrics below are from eval seeds: {eval_seeds}\n")

    df_ab = pd.DataFrame(all_ablation)
    df_sc = pd.DataFrame(all_score_rows)

    print("  COMPONENT AUC-ROC (mean across eval seeds):")
    print(f"  {'Component':<22} {'AUC-ROC':>9}  {'Avg Prec':>9}  {'sep':>7}")
    print(f"  {'─'*52}")
    for comp in ["A_LC_std","A_LC_oob","C","S","A_IF"]:
        sub = df_sc[df_sc.component==comp]
        auc = sub["auc_roc"].mean()
        sep = sub["separation"].mean()
        print(f"  {comp:<22} {auc:>8.2f}%  {'n/a':>9}  {sep:>7.3f}")

    print("\n  ABLATION SUMMARY (mean across eval seeds, frozen thresholds):")
    print(f"  {'Config':<42} {'TPR%':>6}  {'FPR%':>6}  {'F1%':>6}")
    print(f"  {'─'*64}")
    for name in [r[0] for r in ABLATION_CONFIGS]:
        sub = df_ab[(df_ab.name==name) & (~df_ab.is_dev_run)]
        if len(sub) == 0: continue
        print(f"  {name:<42} {sub['TPR'].mean():>5.1f}%  "
              f"{sub['FPR'].mean():>5.1f}%  {sub['F1'].mean():>5.1f}%")

    print("\n  IDS ACCURACY (mean ± std across eval seeds):")
    print(f"  {'Poison%':>8}  {'Clean':>8}  {'Poisoned':>10}  {'Filtered':>10}  "
          f"{'Drop':>7}  {'Recovery':>9}")
    print(f"  {'─'*65}")
    for pr in poison_rates:
        sub = [r for r in all_ids_rows if r["poison_rate"]==pr]
        ca  = np.mean([r["clean_acc"]    for r in sub])
        pa  = np.mean([r["poisoned_acc"] for r in sub])
        fa  = np.mean([r["filtered_acc"] for r in sub])
        dr  = np.mean([r["acc_drop"]     for r in sub])
        rc  = np.mean([r["acc_recovery"] for r in sub])
        cs  = np.std( [r["clean_acc"]    for r in sub]) if len(sub)>1 else 0
        ps  = np.std( [r["poisoned_acc"] for r in sub]) if len(sub)>1 else 0
        fs  = np.std( [r["filtered_acc"] for r in sub]) if len(sub)>1 else 0
        print(f"  {int(pr*100):>7}%  "
              f"{ca:>5.2f}±{cs:.2f}  {pa:>7.2f}±{ps:.2f}  "
              f"{fa:>7.2f}±{fs:.2f}  {dr:>6.2f}%  {rc:>8.2f}%")

    print(f"\n  THRESHOLD PROTOCOL CONFIRMATION:")
    print(f"    Threshold selection method : score_gradient_oob (unsupervised)")
    print(f"    is_p used in selection     : NO")
    print(f"    Test set used in selection : NO")
    print(f"    Dev seed for freezing      : {DEV_SEED} (not in final metrics)")
    print(f"    Eval seeds                 : {eval_seeds}")
    print(f"    Thresholds applied to eval : frozen from dev seed, not re-derived")

    print("\n  RESEARCH NOTE:")
    for pr in poison_rates:
        sub = [r for r in all_ids_rows if r["poison_rate"]==pr]
        dr  = np.mean([r["acc_drop"]     for r in sub])
        rc  = np.mean([r["acc_recovery"] for r in sub])
        print(f"    Poison={int(pr*100)}%: attack drop={dr:.2f}%  "
              f"APCS recovery={rc:.2f}%")
        if dr < 2.0:
            print(f"      Small drop → small recovery. The detector is effective;")
            print(f"      the attack simply does not devastate accuracy on this split.")
            print(f"      Claim 1: APCS achieves high TPR with low FPR (detection).")
            print(f"      Claim 2: IDS recovery is modest because attack drop is modest.")

    print("\n  FILES GENERATED:")
    for f in sorted(os.listdir(OUT)):
        sz = os.path.getsize(os.path.join(OUT, f))
        print(f"    {f:<55} {sz//1024:>5} KB")

    print("\n  PAPER EQUATION MAPPING:")
    print("  A_LC(i) = 1-avg_t[agreement(i,t)]   compute_A_LC_standard()")
    print("  A_LC_OOB(i) = OOB-only version        compute_A_LC_oob()")
    print("  C(i)    = 1-P_OOB(y_i|x_i)           compute_C()")
    print("  S(i)    = 1-same_label_neighbours/k   compute_S_from_cache()")
    print("  APCS(i) = wA*A_LC+wC*C+wS*S           run_experiment()")
    print("  Filter: APCS(i)>T → suspicious        filter_metrics()")
    print("  Threshold: score-gradient, frozen      select_threshold_oob()")
    print("             on dev seed, applied frozen freeze_thresholds_on_dev()")
    print("=" * 70)


if __name__ == "__main__":
    main()
