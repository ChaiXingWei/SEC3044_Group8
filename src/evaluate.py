"""
evaluate.py - Methodology Phase 2, Steps 6-9.

    Step 6  Operating thresholds   T_block (val FPR <= 1%), T_review (val FPR <= 5%)  VALIDATION only
    Step 7  Model selection        best_model = highest validation TPR@1%FPR          VALIDATION only
    Step 8  Performance evaluation later-period TEST metrics, threshold drift, val->test gap,
                                   optional BODMAS transfer
    Step 9  Explainability &       LightGBM TreeSHAP, gain by group, importance agreement,
            robustness             feature-group ablation, Gaussian noise probe

Inputs (from train.py): results/scores.npz, results/data_eval.npz, results/models/*.joblib,
                        results/train_meta.json
Outputs: results/thresholds.json, results/summary.json, results/tables/*.csv,
         results/figures/fig2..fig10 *.png

Example:
    python src/evaluate.py --results results [--bodmas data/bodmas.npz --bodmas-n 20000]
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import common as C

plt = C.set_plot_style()
from matplotlib.patches import Patch  # noqa: E402  (after the headless backend is set)

TARGET_BLOCK_FPR = 0.01     # T_block: validated 1% FPR
TARGET_REVIEW_FPR = 0.05    # T_review: validated 5% FPR
NOISE_SIGMAS = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
SHAP_ROWS = 2000
TOPK_OVERLAP = 20


# =============================================================================
# Loading
# =============================================================================
def load_inputs(results: Path) -> dict:
    """Load everything train.py produced."""
    need = ["train_meta.json", "scores.npz", "data_eval.npz"]
    missing = [n for n in need if not (results / n).exists()]
    if missing:
        sys.exit(f"Missing {missing} in {results}/ - run src/train.py first.")
    meta = C.read_json(results / "train_meta.json")
    sc = np.load(results / "scores.npz")
    names = [m for m in C.MODEL_ORDER if m in meta["models"]]
    with np.load(results / "data_eval.npz") as de:
        data = {k: de[k] for k in ("X_val", "y_val", "X_test", "y_test")}
    return {
        "meta": meta,
        "names": names,
        "y_val": sc["y_val"].astype(int),
        "y_test": sc["y_test"].astype(int),
        "s_val": {m: sc[f"val_{m}"] for m in names},
        "s_test": {m: sc[f"test_{m}"] for m in names},
        "models": {m: joblib.load(results / "models" / f"{m}.joblib") for m in names},
        **data,
    }


# =============================================================================
# STEP 6 - OPERATING THRESHOLDS (validation data only)
# =============================================================================
def compute_thresholds(y_val, s_val: dict, mode: str) -> dict:
    # Methodology Step 6: operating thresholds (VALIDATION data only)
    """For each model: T_block = validation FPR <= 1%, T_review = validation FPR <= 5%.

    T_review is forced to be <= T_block so the REVIEW band [T_review, T_block) is never
    negative. Threshold rule (common.threshold_at_fpr):
        fpr, tpr, thr = roc_curve(y_val, s_val); ok = np.where(fpr <= target)[0]
        t = min(thr[ok[-1]], 1.0) if len(ok) else 1.0
    """
    out = {}
    for m, s in s_val.items():
        t_block = C.threshold_at_fpr(y_val, s, TARGET_BLOCK_FPR)
        t_review = min(C.threshold_at_fpr(y_val, s, TARGET_REVIEW_FPR), t_block)
        out[m] = {"block": t_block, "review": t_review, "mode": mode}
    return out


# =============================================================================
# STEP 7 - MODEL SELECTION (validation data only)
# =============================================================================
def select_best_model(y_val, s_val: dict) -> tuple[str, dict]:
    # Methodology Step 7: model selection (highest VALIDATION TPR@1%FPR)
    """Return (best_model, {model: validation TPR@1%FPR}).

    Only validation scores are passed in, so the test set cannot influence the choice.
    Ties keep the first model in MODEL_ORDER.
    """
    val_tpr = {m: C.tpr_at_fpr(y_val, s, TARGET_BLOCK_FPR) for m, s in s_val.items()}
    best = max(val_tpr, key=lambda m: val_tpr[m])
    return best, val_tpr


# =============================================================================
# STEP 8 - PERFORMANCE EVALUATION ON THE LATER TEST SET
# =============================================================================
def evaluate_test(I: dict, thresholds: dict, mode: str):
    # Methodology Step 8: performance evaluation (TEST metrics, threshold drift, drift gap)
    """Build Table 4 (test metrics at 0.5), Table 5 (operating point) and the drift gap.

    Threshold drift: each model's T_block is applied UNCHANGED to the test scores and
    the realised test FPR is compared with the 1% target.
    """
    t4_rows, t5_rows, drift = [], [], {}
    timing = I["meta"]["timing"]
    for m in I["names"]:
        sv, st = I["s_val"][m], I["s_test"][m]
        met = C.classification_metrics(I["y_test"], st, threshold=0.5)
        t4_rows.append({"model": C.MODEL_LABELS[m], "key": m, **met, "mode": mode})

        tb = thresholds[m]["block"]
        v = C.rates_at_threshold(I["y_val"], sv, tb)
        t = C.rates_at_threshold(I["y_test"], st, tb)
        t5_rows.append({
            "model": C.MODEL_LABELS[m], "key": m,
            "T_block": tb,
            "val_fpr": v["fpr"],
            "test_fpr": t["fpr"],
            "test_detection_rate": t["detection_rate"],
            "test_precision": t["precision"],
            "train_seconds": timing[m]["train_seconds"],
            "ms_per_sample": timing[m]["ms_per_sample"],
            "mode": mode,
        })

        from sklearn.metrics import roc_auc_score
        val_auc, test_auc = float(roc_auc_score(I["y_val"], sv)), met["roc_auc"]
        val_t1 = C.tpr_at_fpr(I["y_val"], sv, 0.01)
        drift[m] = {"val_auc": val_auc, "test_auc": test_auc, "auc_gap": val_auc - test_auc,
                    "val_tpr_at_1pct_fpr": val_t1,
                    "test_tpr_at_1pct_fpr": met["tpr_at_1pct_fpr"],
                    "tpr_at_1pct_gap": val_t1 - met["tpr_at_1pct_fpr"]}
    t4 = pd.DataFrame(t4_rows)
    t5 = pd.DataFrame(t5_rows)
    mean_auc_gap = float(np.mean([d["auc_gap"] for d in drift.values()]))
    return t4, t5, drift, mean_auc_gap


def evaluate_bodmas(I: dict, thresholds: dict, path: str, n: int, seed: int, mode: str):
    # Methodology Step 8: optional transfer test on the unseen BODMAS dataset
    """Score BODMAS with every (unchanged) model and its validated T_block.

    Reports AUC, TPR@1%, TPR@0.1% and the FPR / detection rate at T_block. BODMAS is
    never used for training, thresholds or model selection.
    """
    from sklearn.metrics import roc_auc_score
    Xb, yb = C.load_bodmas(path, n, seed)
    print(f"  BODMAS: {len(yb):,} rows ({int(yb.sum()):,} malware)")
    rows = []
    for m in I["names"]:
        s = C.malware_score(I["models"][m], Xb)
        r = C.rates_at_threshold(yb, s, thresholds[m]["block"])
        rows.append({"model": C.MODEL_LABELS[m], "key": m,
                     "roc_auc": float(roc_auc_score(yb, s)),
                     "tpr_at_1pct_fpr": C.tpr_at_fpr(yb, s, 0.01),
                     "tpr_at_0.1pct_fpr": C.tpr_at_fpr(yb, s, 0.001),
                     "fpr_at_T_block": r["fpr"],
                     "detection_rate_at_T_block": r["detection_rate"],
                     "n_rows": int(len(yb)), "mode": mode})
    return pd.DataFrame(rows)


# =============================================================================
# Figure helpers
# =============================================================================
def _finish(fig, path: Path, mode: str):
    """Add the synthetic banner when needed and save at 200 dpi."""
    if mode == "synthetic":
        fig.text(0.5, 1.0, "SYNTHETIC DATA - NOT REAL RESULTS - DO NOT REPORT",
                 ha="center", va="bottom", color="#c0392b", fontsize=10, fontweight="bold")
    C.save_figure(fig, path)


def _bar_labels(ax, bars, fmt="{:.3f}", fontsize=7, rotation=0, pad=2):
    for b in bars:
        w, h = b.get_width(), b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + w / 2, h), xytext=(0, pad),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=fontsize, rotation=rotation, color="#333333")


def fig2_roc(I, figdir, mode):
    # Methodology Step 8: Figure 2 - ROC curves (full + low-FPR region)
    """Left: ROC curves with AUC in the legend. Right: low-FPR region, log x-axis,
    dotted reference lines at 0.1% and 1% FPR."""
    from sklearn.metrics import auc, roc_curve
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    n_neg = int((I["y_test"] == 0).sum())
    for m in I["names"]:
        fpr, tpr, _ = roc_curve(I["y_test"], I["s_test"][m])
        c = C.MODEL_COLORS[m]
        a1.plot(fpr, tpr, color=c, lw=2, label=f"{C.MODEL_LABELS[m]} (AUC = {auc(fpr, tpr):.4f})")
        k = fpr > 0
        a2.plot(fpr[k], tpr[k], color=c, lw=2, drawstyle="steps-post")
    a1.plot([0, 1], [0, 1], ls="--", color="#999999", lw=1, label="Random (AUC = 0.5)")
    a1.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate (benign flagged)",
           ylabel="True positive rate (malware detected)")
    a1.set_title("ROC curves (test set)", pad=18)        # same height as the right panel
    lo = max(1e-4, 0.5 / max(n_neg, 1))
    a2.set_xscale("log")
    a2.set(xlim=(lo, 1), ylim=(0, 1.01), xlabel="False positive rate (log scale)",
           ylabel="True positive rate (malware detected)")
    a2.set_title("Low-FPR region (test set)", pad=18)
    for x, lab in ((0.001, "0.1% FPR"), (0.01, "1% FPR")):
        a2.axvline(x, ls=":", color="#444444", lw=1.3)
        # label sits just above the plot frame, so it can never cover a curve
        a2.annotate(lab, (x, 1.0), xycoords=("data", "axes fraction"), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom", fontsize=9,
                    color="#444444")
    fig.legend(*a1.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False)
    _finish(fig, figdir / "fig2_roc.png", mode)


def fig3_auc_vs_lowfpr(t4, I, figdir, mode):
    # Methodology Step 8: Figure 3 - ROC-AUC vs TPR@1% vs TPR@0.1% per model
    """Grouped bars per model: test ROC-AUC, TPR@1%FPR and TPR@0.1%FPR with value labels.
    Colour = model; shade + hatch = metric."""
    metrics = [("roc_auc", "ROC-AUC", 1.0, ""), ("tpr_at_1pct_fpr", "TPR @ 1% FPR", 0.65, "//"),
               ("tpr_at_0.1pct_fpr", "TPR @ 0.1% FPR", 0.38, "xx")]
    fig, ax = plt.subplots(figsize=(11, 5.4), layout="constrained")
    x = np.arange(len(I["names"]))
    w = 0.26
    for j, (col, lab, alpha, hatch) in enumerate(metrics):
        for i, m in enumerate(I["names"]):
            v = float(t4.loc[t4.key == m, col].iloc[0])
            b = ax.bar(x[i] + (j - 1) * w, v, w * 0.92, color=C.MODEL_COLORS[m], alpha=alpha,
                       hatch=hatch, edgecolor="white", linewidth=0.5)
            _bar_labels(ax, b, rotation=90, fontsize=7.5)
    ax.set_xticks(x, [C.MODEL_LABELS[m] for m in I["names"]])
    ax.set(ylim=(0, 1.16), ylabel="Score on the later-period test set",
           title="Test ROC-AUC vs detection rate at low false-positive rates")
    ax.set_yticks(np.linspace(0, 1, 6))
    handles = [Patch(facecolor="#777777", alpha=a, hatch=h, edgecolor="white", label=l)
               for _, l, a, h in metrics]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    _finish(fig, figdir / "fig3_auc_vs_lowfpr.png", mode)


def fig4_confusion(I, best, thresholds, figdir, mode):
    # Methodology Step 8: Figure 4 - confusion matrix of best_model at T_block
    """Confusion matrix (counts and row %) of best_model on test at its validated T_block."""
    from sklearn.metrics import confusion_matrix
    tb = thresholds[best]["block"]
    pred = (I["s_test"][best] >= tb).astype(int)
    cm = confusion_matrix(I["y_test"], pred, labels=[0, 1])
    row = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.2, 5.2), layout="constrained")
    im = ax.imshow(row, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    names = [["TN", "FP"], ["FN", "TP"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{names[i][j]}\n{cm[i, j]:,}\n({row[i, j]:.1%} of row)",
                    ha="center", va="center", fontsize=11,
                    color="white" if row[i, j] > 0.55 else "#1a1a1a")
    ax.set_xticks([0, 1], ["Allowed\n(score < T_block)", "Blocked\n(score >= T_block)"])
    ax.set_yticks([0, 1], ["Actual benign", "Actual malware"])
    ax.set_xlabel("Predicted action")
    ax.set_ylabel("True label")
    ax.set_title(f"{C.MODEL_LABELS[best]} on test at T_block = {tb:.4f}\n(validated 1% FPR)")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Row share")
    _finish(fig, figdir / "fig4_confusion_best.png", mode)
    return cm


def fig5_val_vs_test(drift, I, figdir, mode):
    # Methodology Step 8: Figure 5 - validation (training period) vs test (later period)
    """Two slope panels (ROC-AUC, TPR@1%FPR): each line joins a model's validation
    value (training period) to its test value (later period)."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    xs = [0, 1]
    for ax, (kv, kt, title) in zip(axes, [("val_auc", "test_auc", "ROC-AUC"),
                                          ("val_tpr_at_1pct_fpr", "test_tpr_at_1pct_fpr",
                                           "TPR @ 1% FPR")]):
        vals = []
        for m in I["names"]:
            v = [drift[m][kv], drift[m][kt]]
            vals += v
            ax.plot(xs, v, "-o", color=C.MODEL_COLORS[m], lw=2, ms=8,
                    markeredgecolor="white", markeredgewidth=1.5, label=C.MODEL_LABELS[m])
        lo, hi = min(vals), max(vals)
        pad = max(0.01, 0.08 * (hi - lo))
        ax.set_ylim(lo - pad, min(1.0, hi + pad) if hi < 1.0 else 1.0 + pad / 2)
        ax.set_xlim(-0.25, 1.25)
        ax.set_xticks(xs, ["Validation\n(training period)", "Test\n(later period)"])
        ax.set_ylabel(title)
        ax.set_title(f"{title}: validation vs later test")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=len(l), frameon=False)
    _finish(fig, figdir / "fig5_val_vs_test.png", mode)


# =============================================================================
# STEP 9 - EXPLAINABILITY & ROBUSTNESS
# =============================================================================
def lightgbm_treeshap(model, X: np.ndarray) -> np.ndarray:
    # Methodology Step 9: TreeSHAP via LightGBM's built-in exact implementation
    """Exact TreeSHAP values from LightGBM: booster.predict(X, pred_contrib=True).

    The last column is the bias (expected value) and is dropped, giving (n, 2381)
    contributions in log-odds units. The shap package is therefore not required.
    """
    contrib = model.booster_.predict(X, pred_contrib=True)
    return np.asarray(contrib)[:, :-1]


def xgboost_gain_vector(model) -> np.ndarray:
    """XGBoost 'gain' importance as a dense 2381-vector (unused features = 0)."""
    booster = model.get_booster()
    score = booster.get_score(importance_type="gain")
    fn = booster.feature_names or [f"f{i}" for i in range(C.N_FEATURES)]
    pos = {n: i for i, n in enumerate(fn)}
    v = np.zeros(C.N_FEATURES)
    for k, val in score.items():
        v[pos[k]] = val
    return v


def explainability(I, figdir, mode, seed):
    # Methodology Step 9: explainability (SHAP, gain by group, importance agreement)
    """Figures 6-8: LightGBM gain share by group, top-15 mean |SHAP|, and agreement
    between four importance measures (Spearman correlation and top-20 overlap)."""
    from scipy.stats import spearmanr
    out = {}
    lgb = I["models"].get("lightgbm")
    if lgb is None:
        print("  [skip] LightGBM not trained -> no SHAP / gain figures")
        return out
    names = C.feature_names()
    gs = C.group_slices()

    # SHAP on 2,000 random test rows
    rng = np.random.default_rng(seed)
    n = min(SHAP_ROWS, len(I["y_test"]))
    rows = np.sort(rng.choice(len(I["y_test"]), n, replace=False))
    shap = lightgbm_treeshap(lgb, I["X_test"][rows])
    mean_abs = np.abs(shap).mean(axis=0)

    # Figure 6 - share of total split gain by feature group
    gain = lgb.booster_.feature_importance(importance_type="gain").astype(float)
    split = lgb.booster_.feature_importance(importance_type="split").astype(float)
    share = {g: float(gain[s].sum() / gain.sum()) for g, s in gs.items()}
    order = sorted(share, key=share.get)
    fig, ax = plt.subplots(figsize=(8, 4.8), layout="constrained")
    bars = ax.barh(order, [share[g] for g in order], color=C.MODEL_COLORS["lightgbm"], height=0.7)
    for b, g in zip(bars, order):
        ax.annotate(f"{share[g]:.1%}", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlim(0, max(share.values()) * 1.18)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set(xlabel="Share of total LightGBM split gain", ylabel="EMBER v2 feature group",
           title="Which feature groups LightGBM relies on (gain share)")
    ax.grid(axis="y", visible=False)
    _finish(fig, figdir / "fig6_gain_by_group.png", mode)
    top_group = max(share, key=share.get)

    # Figure 7 - top 15 features by mean |SHAP|
    top15 = np.argsort(mean_abs)[::-1][:15]
    fig, ax = plt.subplots(figsize=(8.5, 5.6), layout="constrained")
    labels = [f"{names[i]}  [{i}]" for i in top15][::-1]
    vals = mean_abs[top15][::-1]
    bars = ax.barh(labels, vals, color=C.MODEL_COLORS["lightgbm"], height=0.7)
    for b, v in zip(bars, vals):
        ax.annotate(f"{v:.3f}", (b.get_width(), b.get_y() + b.get_height() / 2),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5)
    ax.set_xlim(0, vals.max() * 1.15)
    ax.set(xlabel="Mean |SHAP value| (log-odds), 2,000 random test rows",
           ylabel="Feature (group #bucket) [column index]",
           title="LightGBM: top 15 features by mean |SHAP| (TreeSHAP)")
    ax.grid(axis="y", visible=False)
    _finish(fig, figdir / "fig7_shap_top15.png", mode)

    # Figure 8 - agreement between four importance measures
    measures = {"LGBM mean|SHAP|": mean_abs, "LGBM gain": gain, "LGBM split count": split}
    if "xgboost" in I["models"]:
        measures["XGBoost gain"] = xgboost_gain_vector(I["models"]["xgboost"])
    else:
        print("  [note] XGBoost not trained -> agreement uses 3 measures")
    keys = list(measures)
    M = np.column_stack([measures[k] for k in keys])
    rho = spearmanr(M)[0]                     # 4x4 matrix of pairwise Spearman rho
    if np.ndim(rho) == 0:                      # only 2 measures -> scipy returns a scalar
        rho = np.array([[1.0, rho], [rho, 1.0]])
    tops = [set(np.argsort(M[:, j])[::-1][:TOPK_OVERLAP]) for j in range(len(keys))]
    ov = np.array([[len(a & b) / TOPK_OVERLAP for b in tops] for a in tops])
    off = ~np.eye(len(keys), dtype=bool)
    mean_rho, mean_ov = float(rho[off].mean()), float(ov[off].mean())

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    for ax, mat, title, fmt in [
            (axes[0], rho, f"Spearman rank correlation (all {C.N_FEATURES} features)\n"
                           f"mean off-diagonal = {mean_rho:.3f}", "{:.2f}"),
            (axes[1], ov, f"Top-{TOPK_OVERLAP} feature overlap (share of {TOPK_OVERLAP})\n"
                          f"mean off-diagonal = {mean_ov:.3f}", "{:.2f}")]:
        im = ax.imshow(mat, cmap="Blues", vmin=min(0.0, float(mat.min())), vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(keys)), keys, rotation=25, ha="right")
        ax.set_yticks(range(len(keys)), keys)
        for i in range(len(keys)):
            for j in range(len(keys)):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center", fontsize=10,
                        color="white" if mat[i, j] > 0.6 else "#1a1a1a")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Do different importance measures agree?", fontweight="bold")
    _finish(fig, figdir / "fig8_importance_agreement.png", mode)

    out = {
        "shap_rows": int(n),
        "gain_share_by_group": share,
        "top_gain_group": top_group,
        "top_gain_group_share": share[top_group],
        "top_shap_feature": {"feature": names[top15[0]], "index": int(top15[0]),
                             "group": C.feature_group_of(top15[0]),
                             "mean_abs_shap": float(mean_abs[top15[0]])},
        "top15_shap": [{"rank": r + 1, "feature": names[i], "index": int(i),
                        "group": C.feature_group_of(i), "mean_abs_shap": float(mean_abs[i])}
                       for r, i in enumerate(top15)],
        "importance_agreement": {
            "measures": keys,
            "spearman": rho.tolist(),
            "top20_overlap": ov.tolist(),
            "mean_spearman_offdiag": mean_rho,
            "mean_top20_overlap_offdiag": mean_ov,
        },
    }
    return out


def group_ablation(I, thresholds, figdir, mode):
    # Methodology Step 9: robustness - feature-group ablation (LightGBM, XGBoost)
    """Zero one feature group at a time on the TEST malware rows and measure the drop in
    detection rate (percentage points) at each model's validated T_block."""
    models = [m for m in ("lightgbm", "xgboost") if m in I["models"]]
    if not models:
        print("  [skip] neither LightGBM nor XGBoost trained -> no ablation")
        return {}
    Xm = I["X_test"][I["y_test"] == 1].copy()
    gs = C.group_slices()
    res = {}
    for m in models:
        tb = thresholds[m]["block"]
        base = float(np.mean(C.malware_score(I["models"][m], Xm) >= tb))
        drops = {}
        for g, s in gs.items():
            saved = Xm[:, s].copy()
            Xm[:, s] = 0.0
            dr = float(np.mean(C.malware_score(I["models"][m], Xm) >= tb))
            Xm[:, s] = saved
            drops[g] = (base - dr) * 100.0
        res[m] = {"baseline_detection_rate": base, "drop_pp": drops}

    groups = list(gs)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.6), layout="constrained")
    h = 0.8 / len(models)
    y = np.arange(len(groups))
    for k, m in enumerate(models):
        vals = [res[m]["drop_pp"][g] for g in groups]
        # first model in the legend is drawn as the upper bar of each pair
        bars = ax.barh(y - (k - (len(models) - 1) / 2) * h, vals, h * 0.9,
                       color=C.MODEL_COLORS[m],
                       label=f"{C.MODEL_LABELS[m]} (baseline detection "
                             f"{res[m]['baseline_detection_rate']:.1%})")
        for b, v in zip(bars, vals):
            label = "0.0" if abs(v) < 0.05 else f"{v:+.1f}"   # avoid "-0.0" for tiny values
            ax.annotate(label, (b.get_width(), b.get_y() + b.get_height() / 2),
                        xytext=(3 if v >= 0 else -3, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=7.5)
    allv = [v for m in models for v in res[m]["drop_pp"].values()]
    lo, hi = min(0.0, min(allv)), max(0.0, max(allv))
    span = max(hi - lo, 1.0)
    ax.set_xlim(lo - 0.12 * span, hi + 0.15 * span)
    ax.axvline(0, color="#444444", lw=0.8)
    ax.set_yticks(y, groups)
    ax.set(xlabel="Drop in test detection rate at T_block (percentage points)",
           ylabel="Feature group set to zero",
           title="Feature-group ablation on test malware")
    ax.grid(axis="y", visible=False)
    fig.legend(loc="outside lower center", ncol=len(models), frameon=False)
    _finish(fig, figdir / "fig9_group_ablation.png", mode)
    return res


def noise_probe(I, thresholds, figdir, mode, seed):
    # Methodology Step 9: robustness - relative Gaussian noise probe
    """Detection rate of every model at its T_block on TEST malware perturbed as
    X * (1 + sigma * N(0,1)), sigma in [0, 0.05, 0.1, 0.2, 0.3, 0.5]. The same noise
    draw is used for every model at a given sigma, so models are compared fairly."""
    Xm = I["X_test"][I["y_test"] == 1]
    rng = np.random.default_rng(seed)
    curves = {m: [] for m in I["names"]}
    for sigma in NOISE_SIGMAS:
        Xn = Xm * (1.0 + sigma * rng.standard_normal(Xm.shape, dtype=np.float32)) if sigma else Xm
        for m in I["names"]:
            curves[m].append(float(np.mean(
                C.malware_score(I["models"][m], Xn) >= thresholds[m]["block"])))
    fig, ax = plt.subplots(figsize=(8.5, 5.4), layout="constrained")
    for m in I["names"]:
        ax.plot(NOISE_SIGMAS, curves[m], "-o", color=C.MODEL_COLORS[m], lw=2, ms=8,
                markeredgecolor="white", markeredgewidth=1.5, label=C.MODEL_LABELS[m])
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xticks(NOISE_SIGMAS)
    ax.set(xlabel="Relative noise level sigma  (X * (1 + sigma * N(0,1)))",
           ylabel="Test malware detection rate at T_block",
           title="Robustness to relative Gaussian feature noise")
    fig.legend(loc="outside lower center", ncol=len(I["names"]), frameon=False)
    _finish(fig, figdir / "fig10_noise.png", mode)
    return {"sigmas": NOISE_SIGMAS, "detection_rate": curves}


# =============================================================================
# Main
# =============================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Steps 6-9: thresholds, selection, evaluation, "
                                            "explainability and robustness.")
    p.add_argument("--results", default="results")
    p.add_argument("--bodmas", default=None, help="optional data/bodmas.npz (transfer test)")
    p.add_argument("--bodmas-n", type=int, default=20000, help="BODMAS rows to sample")
    p.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    args = p.parse_args(argv)

    res = Path(args.results)
    figdir, tabdir = res / "figures", res / "tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)

    I = load_inputs(res)
    mode = I["meta"]["mode"]
    if mode == "synthetic":
        print(C.SYNTHETIC_WARNING)
    print(f"Evaluating {len(I['names'])} models | mode={mode} profile={I['meta']['profile']} | "
          f"VAL {len(I['y_val']):,}  TEST {len(I['y_test']):,}")

    print("Step 6: operating thresholds (validation only)")
    thresholds = compute_thresholds(I["y_val"], I["s_val"], mode)
    C.write_json(res / "thresholds.json", thresholds)
    for m, t in thresholds.items():
        print(f"  {C.MODEL_LABELS[m]:<20} T_block={t['block']:.6f}  T_review={t['review']:.6f}")

    print("Step 7: model selection (validation only)")
    best, val_tpr = select_best_model(I["y_val"], I["s_val"])
    for m in I["names"]:
        print(f"  {C.MODEL_LABELS[m]:<20} validation TPR@1%FPR = {val_tpr[m]:.4f}"
              + ("   <- best_model" if m == best else ""))

    print("Step 8: performance evaluation on the later TEST set")
    t4, t5, drift, mean_auc_gap = evaluate_test(I, thresholds, mode)
    t4.drop(columns="key").round(4).to_csv(tabdir / "table4_test_metrics.csv", index=False)
    t5_out = t5.drop(columns="key").copy()
    for c in ["val_fpr", "test_fpr", "test_detection_rate", "test_precision"]:
        t5_out[c] = t5_out[c].round(4)
    t5_out["train_seconds"] = t5_out["train_seconds"].round(2)
    t5_out["ms_per_sample"] = t5_out["ms_per_sample"].round(4)
    t5_out.to_csv(tabdir / "table5_operating_point.csv", index=False)  # T_block unrounded
    print("  wrote tables/table4_test_metrics.csv, tables/table5_operating_point.csv")
    print(t5_out.drop(columns="mode").to_string(index=False))

    bodmas = None
    if args.bodmas:
        print("Step 8 (optional): BODMAS transfer test")
        tb = evaluate_bodmas(I, thresholds, args.bodmas, args.bodmas_n, args.seed, mode)
        tb.drop(columns="key").round(4).to_csv(tabdir / "table_bodmas_transfer.csv", index=False)
        print("  wrote tables/table_bodmas_transfer.csv")
        bodmas = tb.drop(columns="mode").to_dict(orient="records")
    elif (tabdir / "table_bodmas_transfer.csv").exists():
        (tabdir / "table_bodmas_transfer.csv").unlink()   # stale table from an earlier run

    print("Step 8 figures")
    fig2_roc(I, figdir, mode)
    fig3_auc_vs_lowfpr(t4, I, figdir, mode)
    cm = fig4_confusion(I, best, thresholds, figdir, mode)
    fig5_val_vs_test(drift, I, figdir, mode)

    print("Step 9: explainability & robustness")
    expl = explainability(I, figdir, mode, args.seed)
    ablation = group_ablation(I, thresholds, figdir, mode)
    noise = noise_probe(I, thresholds, figdir, mode, args.seed)

    best_row = t5[t5.key == best].iloc[0]
    summary = {
        "mode": mode,
        "profile": I["meta"]["profile"],
        "seed": I["meta"]["seed"],
        "trees": I["meta"]["trees"],
        "sizes": I["meta"]["sizes"],
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Step 6-7
        "thresholds": {m: {"block": t["block"], "review": t["review"]}
                       for m, t in thresholds.items()},
        "best_model": best,
        "selection_rule": "highest validation TPR@1%FPR",
        "validation_tpr_at_1pct_fpr": val_tpr,
        # Step 8
        "table4_test_metrics": t4.drop(columns="mode").to_dict(orient="records"),
        "table5_operating_point": t5.drop(columns="mode").to_dict(orient="records"),
        "drift": drift,
        "mean_val_to_test_auc_gap": mean_auc_gap,
        "best_model_fpr": {"model": best, "target_fpr": TARGET_BLOCK_FPR,
                           "validation_fpr": float(best_row.val_fpr),
                           "realised_test_fpr": float(best_row.test_fpr),
                           "test_detection_rate": float(best_row.test_detection_rate)},
        "best_model_confusion_at_T_block": {"tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
                                            "fn": int(cm[1, 0]), "tp": int(cm[1, 1])},
        "bodmas_transfer": bodmas,
        # Step 9
        **expl,
        "ablation": ablation,
        "noise": noise,
        "figures": sorted(p.name for p in figdir.glob("fig*.png")),
    }
    C.write_json(res / "summary.json", summary)
    print(f"\nbest_model = {best} (selected on VALIDATION TPR@1%FPR = {val_tpr[best]:.4f})")
    print(f"  T_block = {thresholds[best]['block']:.6f}: target FPR 1.00%, realised test FPR "
          f"{best_row.test_fpr:.2%}, test detection rate {best_row.test_detection_rate:.2%}")
    print(f"  mean validation->test AUC gap = {mean_auc_gap:+.4f}")
    print(f"Wrote {res / 'thresholds.json'} and {res / 'summary.json'}")
    if mode == "synthetic":
        print(C.SYNTHETIC_WARNING)


if __name__ == "__main__":
    main()
