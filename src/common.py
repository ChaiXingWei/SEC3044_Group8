"""
common.py - shared building blocks for the malware-detection pipeline.

Methodology coverage (see README, "3-phase / 10-step methodology"):
    Step 1  Dataset acquisition      -> load_ember_memmaps(), load_bodmas()
    Step 2  Feature representation   -> EMBER_V2_GROUPS, group_slices(), feature_names(), feature_group_of()
    Step 3  Sampling & data splitting-> PROFILES, sample_and_split(), make_synthetic_pool()
    Step 4  Pre-processing           -> sanitize(), clip10(), make_scaled_pipeline()
Also: evaluation metrics (TPR@FPR, operating thresholds) and the shared plot style,
so that train.py, evaluate.py and pipeline_demo.py all use the SAME definitions.

Nothing in this module downloads, opens or executes a Windows executable.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

# Global constants
DEFAULT_SEED = 42                     # random seed used everywhere (CLI --seed)
N_FEATURES = 2381                     # EMBER feature version 2 vector length

# Canonical model keys (file names in results/models/) in a FIXED order. The order
# also fixes each model's colour, so the colour follows the model in every figure.
MODEL_ORDER = ["logistic_regression", "random_forest", "xgboost", "lightgbm", "mlp"]
MODEL_LABELS = {
    "logistic_regression": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "lightgbm": "LightGBM",
    "mlp": "MLP",
}
# Validated categorical palette (slots 1-5: blue, orange, aqua, yellow, magenta).
MODEL_COLORS = {
    "logistic_regression": "#2a78d6",
    "random_forest": "#eb6834",
    "xgboost": "#1baf7a",
    "lightgbm": "#eda100",
    "mlp": "#e87ba4",
}

# Sampling profiles (Step 3). n_train = balanced labelled training rows (later split
# 80/20 into FIT/VALIDATION), n_test = random rows of the EMBER test set, trees =
# number of boosting rounds (RF uses min(trees, 300)).
PROFILES = {
    "smoke": {"n_train": 4_000, "n_test": 2_000, "trees": 150},
    "quick": {"n_train": 20_000, "n_test": 10_000, "trees": 400},   # the report's setting
    "full": {"n_train": 200_000, "n_test": 50_000, "trees": 1_000},  # needs ~16 GB RAM
}

SYNTHETIC_WARNING = (
    "\n" + "!" * 78 + "\n"
    "!!  SYNTHETIC MODE: the data is randomly generated and only EMBER-SHAPED.     !!\n"
    "!!  These numbers are NOT real results and must NEVER be reported.            !!\n"
    "!!  Use --mode ember with the vectorised EMBER-2018 files for the report.     !!\n"
    + "!" * 78 + "\n"
)


# =============================================================================
# STEP 2 - FEATURE REPRESENTATION (EMBER v2 layout, defined ONCE)
# =============================================================================
# Methodology Step 2: feature representation.
# The EMBER v2 vector is the concatenation of these 9 feature groups, in this order.
EMBER_V2_GROUPS = [
    ("ByteHistogram", 256),
    ("ByteEntropyHistogram", 256),
    ("Strings", 104),
    ("General", 10),
    ("Header", 62),
    ("Section", 255),
    ("Imports", 1280),
    ("Exports", 128),
    ("DataDirectories", 30),
]
assert sum(n for _, n in EMBER_V2_GROUPS) == N_FEATURES


def group_slices() -> dict[str, slice]:
    # Methodology Step 2: feature representation (group -> column slice)
    """Return an ordered {group name: slice of columns} map for the EMBER v2 layout.

    Example: group_slices()["Imports"] == slice(953, 2233).
    """
    out, start = {}, 0
    for name, size in EMBER_V2_GROUPS:
        out[name] = slice(start, start + size)
        start += size
    return out


def feature_names() -> list[str]:
    # Methodology Step 2: feature representation (human-readable names)
    """Return 2,381 readable feature names such as "Imports #12" (index within its group).

    EMBER hashes imports/section names into fixed buckets, so a bucket number is the
    finest name available without the original raw JSON.
    """
    names = []
    for name, size in EMBER_V2_GROUPS:
        names.extend(f"{name} #{i}" for i in range(size))
    return names


_GROUP_OF_INDEX = np.concatenate(
    [np.full(size, gi, dtype=np.int16) for gi, (_, size) in enumerate(EMBER_V2_GROUPS)]
)


def feature_group_of(index: int) -> str:
    # Methodology Step 2: feature representation (column -> group)
    """Return the feature-group name of a column index, e.g. feature_group_of(1000) == "Imports"."""
    if not 0 <= int(index) < N_FEATURES:
        raise IndexError(f"feature index {index} outside 0..{N_FEATURES - 1}")
    return EMBER_V2_GROUPS[int(_GROUP_OF_INDEX[int(index)])][0]


# =============================================================================
# STEP 1 - DATASET ACQUISITION
# =============================================================================
VECTORISE_HELP = """
EMBER-2018 vectorised files not found in: {data_dir}
Expected: X_train.dat, y_train.dat, X_test.dat, y_test.dat

These are created ONCE, outside this project's environment, with the official
ember package in a separate Python 3.10 env (ember needs scikit-learn < 1.2):

    uv venv --python 3.10 ember-env
    uv pip install --python ember-env/Scripts/python.exe "scikit-learn==1.1.3" "numpy==1.23.5" pandas tqdm "lightgbm==4.5.0" "lief==0.12.3" "ember @ git+https://github.com/elastic/ember.git"
    ember-env/Scripts/python -c "import ember; ember.create_vectorized_features('{data_dir_posix}')"

(First download https://ember.elastic.co/ember_dataset_2018_2.tar.bz2 and extract it
to {data_dir_posix}; see README.md, "Getting EMBER-2018".)
Or run with --mode synthetic to smoke-test the code (NOT real results).
"""


def _open_memmap_pair(x_path: Path, y_path: Path) -> tuple[np.memmap, np.memmap]:
    """Open one (X, y) pair of ember .dat files read-only; N comes from the y file length."""
    y = np.memmap(y_path, dtype=np.float32, mode="r")
    n = y.shape[0]
    expected = n * N_FEATURES * np.dtype(np.float32).itemsize
    actual = os.path.getsize(x_path)
    if actual != expected:
        raise ValueError(
            f"{x_path} has {actual:,} bytes but {n:,} rows x {N_FEATURES} float32 needs "
            f"{expected:,}. Was it vectorised with feature_version=2?"
        )
    X = np.memmap(x_path, dtype=np.float32, mode="r", shape=(n, N_FEATURES))
    return X, y


def load_ember_memmaps(data_dir: str | Path):
    # Methodology Step 1: dataset acquisition (EMBER-2018 v2, read via np.memmap)
    """Open the vectorised EMBER-2018 v2 files as read-only memory maps.

    Nothing is read into RAM here; only rows selected in Step 3 are read later.
    Does NOT import ember (vectorisation happens once in a separate environment).

    Returns (X_train, y_train, X_test, y_test) memmaps. y_train contains -1 for the
    200,000 unlabelled rows of EMBER-2018's 800,000 training rows (discarded in Step 3).
    """
    d = Path(data_dir)
    files = [d / f for f in ("X_train.dat", "y_train.dat", "X_test.dat", "y_test.dat")]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(
            VECTORISE_HELP.format(data_dir=d.resolve(), data_dir_posix=d.as_posix())
            + f"\nMissing: {', '.join(missing)}"
        )
    X_train, y_train = _open_memmap_pair(files[0], files[1])
    X_test, y_test = _open_memmap_pair(files[2], files[3])
    return X_train, y_train, X_test, y_test


def load_bodmas(path: str | Path, n: int | None, seed: int):
    # Methodology Step 1: dataset acquisition (optional BODMAS transfer set)
    """Load the optional BODMAS file (npz with X [N, 2381] and y, 0=benign, 1=malware).

    Used ONLY as an unseen-dataset transfer test in Step 8, never for training or
    any decision. If n is given, a random subset of n rows is drawn (seeded).
    """
    with np.load(path) as z:
        X, y = z["X"], z["y"].astype(np.int8)
    if X.shape[1] != N_FEATURES:
        raise ValueError(f"BODMAS X has {X.shape[1]} columns, expected {N_FEATURES}")
    if n is not None and n < len(y):
        idx = np.sort(np.random.default_rng(seed).choice(len(y), size=n, replace=False))
        X, y = X[idx], y[idx]
    return sanitize(np.asarray(X, dtype=np.float32)), y


# =============================================================================
# STEP 3 - SAMPLING AND DATA SPLITTING
# =============================================================================
def _read_rows(X, idx: np.ndarray, chunk: int = 5_000) -> np.ndarray:
    """Read only the requested rows (sorted indices) from a memmap, chunk by chunk.

    Sorted indices make the reads sequential on disk; the full matrix is never loaded.
    """
    idx = np.sort(np.asarray(idx))
    out = np.empty((len(idx), X.shape[1]), dtype=np.float32)
    for s in range(0, len(idx), chunk):
        out[s:s + chunk] = X[idx[s:s + chunk]]
    return out


def sample_and_split(X_train, y_train, X_test, y_test, n_train: int, n_test: int, seed: int):
    # Methodology Step 3: sampling and data splitting
    """Build the FIT / VALIDATION / TEST sets exactly as the methodology describes.

    1. Discard unlabelled rows (y == -1).
    2. Class-balanced subsample of n_train labelled training rows (n_train/2 per class).
    3. Stratified 80/20 split -> FIT (training only) and VALIDATION (all decisions:
       thresholds and model selection).
    4. Random sample of n_test rows of the EMBER test set -> the later-period TEST
       hold-out, never used for any decision.
    Only the sampled rows (sorted indices) are read from the memmaps.

    Returns a dict with X_fit, y_fit, X_val, y_val, X_test, y_test (float32 / int8)
    and the sampled indices (for traceability).
    """
    from sklearn.model_selection import train_test_split

    rng = np.random.default_rng(seed)
    y_train = np.asarray(y_train)
    y_test_all = np.asarray(y_test)

    # 1. discard unlabelled rows
    labelled = np.flatnonzero(y_train != -1)
    ben = labelled[y_train[labelled] == 0]
    mal = labelled[y_train[labelled] == 1]

    # 2. class-balanced subsample
    half = n_train // 2
    if half > min(len(ben), len(mal)):
        raise ValueError(f"n_train={n_train} needs {half} rows per class; only "
                         f"{len(ben)} benign / {len(mal)} malware labelled rows exist")
    train_idx = np.sort(np.concatenate([rng.choice(ben, half, replace=False),
                                        rng.choice(mal, half, replace=False)]))
    X_pool = _read_rows(X_train, train_idx)
    y_pool = y_train[train_idx].astype(np.int8)

    # 3. stratified 80/20 split into FIT and VALIDATION
    X_fit, X_val, y_fit, y_val, idx_fit, idx_val = train_test_split(
        X_pool, y_pool, train_idx, test_size=0.20, stratify=y_pool, random_state=seed)

    # 4. random later-period TEST sample (only labelled rows; EMBER test has none unlabelled)
    test_candidates = np.flatnonzero(y_test_all != -1)
    n_test = min(n_test, len(test_candidates))
    test_idx = np.sort(rng.choice(test_candidates, n_test, replace=False))
    X_te = _read_rows(X_test, test_idx)
    y_te = y_test_all[test_idx].astype(np.int8)

    return {
        "X_fit": sanitize(X_fit), "y_fit": y_fit,
        "X_val": sanitize(X_val), "y_val": y_val,
        "X_test": sanitize(X_te), "y_test": y_te,
        "idx_fit": idx_fit, "idx_val": idx_val, "idx_test": test_idx,
    }


def make_synthetic_pool(n_train: int, n_test: int, seed: int):
    # Methodology Step 3: synthetic mode (code smoke-test ONLY - never report)
    """Generate EMBER-SHAPED fake data so the code can be smoke-tested without EMBER.

    Design (all deliberate, documented for the Q&A):
      * shape (N, 2381) float32 in the EMBER v2 group layout;
      * the class signal lives in three groups only: Imports (binary hashed buckets,
        malware sets some buckets more often), ByteEntropyHistogram (mean shift) and
        Section;
      * the Section signal is NON-LINEAR (malware has a larger spread in some Section
        columns, and an XOR pattern sign(s0) == sign(s1)), which a linear model
        cannot use but trees can, so tree models beat linear models;
      * 5% label noise (labels flipped at random after generation);
      * the test pool is slightly shifted (entropy mean and import rate), mimicking
        later-period drift;
      * ~10% of training rows are unlabelled (y = -1) so the Step 3 discard path runs.
    Returns (X_train, y_train, X_test, y_test) in-memory arrays with the same meaning
    as the EMBER memmaps, ready for sample_and_split().
    """
    rng = np.random.default_rng(seed)
    gs = group_slices()
    cols = np.arange(N_FEATURES)
    ent = cols[gs["ByteEntropyHistogram"]][:48]   # linear signal: mean shift
    imp = cols[gs["Imports"]][:150]               # linear signal: higher import rate
    sec_var = cols[gs["Section"]][2:14]           # non-linear signal: larger spread
    s0, s1 = cols[gs["Section"]][0], cols[gs["Section"]][1]   # non-linear signal: XOR
    n_imp = gs["Imports"].stop - gs["Imports"].start

    def generate(n: int, shift: float):
        y = (rng.random(n) < 0.5).astype(np.float32)          # class drawn first
        m = y[:, None] == 1
        X = rng.normal(0.0, 1.0, size=(n, N_FEATURES)).astype(np.float32)
        # Imports are binary hashed buckets in EMBER -> 0/1 with a base rate of 20%.
        X[:, gs["Imports"]] = (rng.random((n, n_imp)) < 0.20 + shift * 0.2).astype(np.float32)
        X[:, imp] = (rng.random((n, len(imp))) < np.where(m, 0.29, 0.20) + shift * 0.2)
        X[:, ent] += np.where(m, 0.22, 0.0) + shift
        X[:, sec_var] *= np.where(m, 1.9, 1.0)                # variance difference
        # XOR: malware mostly has sign(s0) == sign(s1), benign mostly opposite signs.
        agree = np.where(y == 1, rng.random(n) < 0.85, rng.random(n) < 0.15)
        X[:, s1] = np.abs(X[:, s1]) * np.sign(X[:, s0]) * np.where(agree, 1.0, -1.0)
        flip = rng.random(n) < 0.05                           # 5% label noise
        y[flip] = 1.0 - y[flip]
        return X, y

    n_pool = int(np.ceil(n_train * 1.6))                     # room for balancing + unlabelled
    X_tr, y_tr = generate(n_pool, shift=0.0)
    y_tr[rng.random(n_pool) < 0.10] = -1.0                   # unlabelled rows, like EMBER
    X_te, y_te = generate(n_test, shift=0.15)                # slight later-period shift
    return X_tr, y_tr, X_te, y_te


# =============================================================================
# STEP 4 - PRE-PROCESSING
# =============================================================================
def sanitize(X: np.ndarray) -> np.ndarray:
    # Methodology Step 4: pre-processing (NaN/inf -> 0, all models)
    """Replace NaN and +/-inf with 0 (in place when possible) and return float32."""
    X = np.asarray(X, dtype=np.float32)
    if not X.flags.writeable:
        X = X.copy()
    return np.nan_to_num(X, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def clip10(X):
    # Methodology Step 4: pre-processing (clip standardised values to [-10, 10])
    """Clip standardised features to [-10, 10].

    Module-level (not a lambda) so joblib can pickle the sklearn pipelines that use it.
    """
    return np.clip(X, -10.0, 10.0)


def make_scaled_pipeline(estimator):
    # Methodology Step 4: pre-processing (StandardScaler -> clip, LR and MLP ONLY)
    """Wrap an estimator as StandardScaler -> clip[-10, 10] -> estimator.

    Used ONLY for Logistic Regression and the MLP; tree models get raw features.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    return Pipeline([
        ("scale", StandardScaler()),
        ("clip", FunctionTransformer(clip10, validate=False)),
        ("clf", estimator),
    ])


# =============================================================================
# METRICS AND OPERATING THRESHOLDS (used by Steps 6-8 and the demo)
# =============================================================================
def malware_score(model, X: np.ndarray) -> np.ndarray:
    """Return P(malware) for each row (column 1 of predict_proba)."""
    return model.predict_proba(X)[:, 1].astype(np.float64)


def tpr_at_fpr(y_true, scores, target_fpr: float) -> float:
    """TPR at a target FPR, linearly interpolated from the ROC curve (Step 8 metric)."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, scores)
    return float(np.interp(target_fpr, fpr, tpr))


def threshold_at_fpr(y_val, s_val, target: float) -> float:
    # Methodology Step 6: operating thresholds (threshold whose VALIDATION FPR <= target)
    """Return the lowest ROC threshold whose validation FPR is <= target (capped at 1.0).

    Exactly as specified:
        fpr, tpr, thr = roc_curve(y_val, s_val); ok = np.where(fpr <= target)[0]
        t = min(thr[ok[-1]], 1.0) if len(ok) else 1.0
    A sample is flagged when score >= t.
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thr = roc_curve(y_val, s_val)
    ok = np.where(fpr <= target)[0]
    t = min(thr[ok[-1]], 1.0) if len(ok) else 1.0
    return float(t)


def rates_at_threshold(y_true, scores, t: float) -> dict:
    """FPR, detection rate (TPR) and precision when flagging score >= t."""
    y_true = np.asarray(y_true)
    flag = np.asarray(scores) >= t
    tp = int(np.sum(flag & (y_true == 1)))
    fp = int(np.sum(flag & (y_true == 0)))
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    return {
        "fpr": fp / n_neg if n_neg else float("nan"),
        "detection_rate": tp / n_pos if n_pos else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
    }


def classification_metrics(y_true, scores, threshold: float = 0.5) -> dict:
    """All Table 4 metrics: threshold metrics at `threshold` plus ranking metrics."""
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                                 matthews_corrcoef, precision_score, recall_score,
                                 roc_auc_score)

    y_pred = (np.asarray(scores) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),   # = detection rate
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "tpr_at_1pct_fpr": tpr_at_fpr(y_true, scores, 0.01),
        "tpr_at_0.1pct_fpr": tpr_at_fpr(y_true, scores, 0.001),
    }


# =============================================================================
# I/O HELPERS AND PLOT STYLE
# =============================================================================
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return o.as_posix()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path: str | Path, obj) -> None:
    """Write pretty JSON, converting numpy types."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def read_json(path: str | Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def library_versions() -> dict:
    """Versions of the libraries whose pickles must match between train and scan envs."""
    import joblib
    import sklearn
    out = {"python": sys.version.split()[0], "numpy": np.__version__,
           "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
    for mod in ("lightgbm", "xgboost"):
        try:
            out[mod] = __import__(mod).__version__
        except ImportError:
            out[mod] = None
    return out


def set_plot_style():
    """Shared matplotlib style: 200 dpi PNGs, readable fonts, recessive grid."""
    import matplotlib
    matplotlib.use("Agg")                # headless: figures are written to files only
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.15,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    })
    return plt


def save_figure(fig, path: str | Path) -> None:
    """Save a figure as a 200-dpi PNG (tight bbox so no label is clipped) and close it."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  wrote {path}")
