"""
train.py - Methodology Phase 2, Step 5: train the five models.

Pipeline:
    Step 1  open EMBER-2018 v2 memmaps (or generate synthetic data with --mode synthetic)
    Step 3  balanced subsample -> stratified 80/20 FIT / VALIDATION split, random TEST sample
    Step 4  NaN/inf -> 0 (all models); StandardScaler + clip[-10,10] for LR and MLP only
    Step 5  train LR, RF, XGBoost, LightGBM, MLP on FIT; record train time and latency

Outputs (in --out, default results/):
    models/<name>.joblib   fitted models
    scores.npz             validation + test scores per model, plus y_val and y_test
    data_eval.npz          X_val, y_val, X_test, y_test (used by evaluate.py and the demo)
    train_meta.json        mode, profile, seed, sizes, timings, latency, library versions

Example:
    python src/train.py --mode ember --data-dir data/ember2018 --profile quick
    python src/train.py --mode synthetic --profile smoke      # code smoke-test ONLY
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import joblib
import numpy as np

import common as C


def build_models(trees: int, seed: int) -> dict:
    # Methodology Step 5: model training (the five models with their exact settings)
    """Return {model key: unfitted estimator} with exactly the settings of the methodology.

    | Model               | Settings                                                        |
    | Logistic Regression | StandardScaler -> clip[-10,10] -> LogisticRegression(C=0.1, max_iter=2000)
    | Random Forest       | n_estimators=min(trees,300), max_features="sqrt", min_samples_leaf=2
    | XGBoost             | n_estimators=trees, max_depth=8, lr=0.05, subsample=0.8, colsample_bytree=0.5, hist
    | LightGBM            | n_estimators=trees, num_leaves=64, lr=0.05, subsample=0.8 (freq 1), colsample_bytree=0.5
    | MLP                 | StandardScaler -> clip[-10,10] -> MLPClassifier((256, 64), early_stopping=True, max_iter=200)
    random_state=seed everywhere so results are reproducible.
    """
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from xgboost import XGBClassifier

    return {
        "logistic_regression": C.make_scaled_pipeline(
            LogisticRegression(C=0.1, max_iter=2000, random_state=seed)),
        "random_forest": RandomForestClassifier(
            n_estimators=min(trees, 300), max_features="sqrt", min_samples_leaf=2,
            n_jobs=-1, random_state=seed),
        "xgboost": XGBClassifier(
            n_estimators=trees, max_depth=8, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.5, tree_method="hist", eval_metric="logloss",
            random_state=seed, n_jobs=-1),
        "lightgbm": LGBMClassifier(
            n_estimators=trees, num_leaves=64, learning_rate=0.05, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.5, verbose=-1, random_state=seed, n_jobs=-1),
        "mlp": C.make_scaled_pipeline(
            MLPClassifier(hidden_layer_sizes=(256, 64), early_stopping=True, max_iter=200,
                          random_state=seed)),
    }


def load_data(args) -> tuple[dict, dict]:
    # Methodology Steps 1 + 3: dataset acquisition, sampling and data splitting
    """Load EMBER memmaps (or synthetic data) and build FIT / VALIDATION / TEST sets."""
    prof = dict(C.PROFILES[args.profile])
    if args.n_train:
        prof["n_train"] = args.n_train
    if args.n_test:
        prof["n_test"] = args.n_test

    if args.mode == "synthetic":
        print(C.SYNTHETIC_WARNING)
        pools = C.make_synthetic_pool(prof["n_train"], prof["n_test"], args.seed)
    else:
        pools = C.load_ember_memmaps(args.data_dir)
        print(f"EMBER memmaps: train {pools[0].shape}, test {pools[2].shape}")

    data = C.sample_and_split(*pools, n_train=prof["n_train"], n_test=prof["n_test"],
                              seed=args.seed)
    return data, prof


def train_all(models: dict, data: dict) -> tuple[dict, dict, dict]:
    # Methodology Step 5: model training (fit, time, score, latency)
    """Fit every model on FIT; score VALIDATION and TEST; time training and inference.

    Inference latency = wall-clock time of predict_proba on the whole TEST sample,
    divided by the number of test rows, in milliseconds per sample.
    """
    fitted, scores, timing = {}, {}, {}
    for i, (name, model) in enumerate(models.items(), 1):
        print(f"[{i}/{len(models)}] {C.MODEL_LABELS[name]:<20} training on "
              f"{len(data['y_fit']):,} FIT rows ...", flush=True)
        t0 = time.perf_counter()
        model.fit(data["X_fit"], data["y_fit"])
        train_s = time.perf_counter() - t0

        s_val = C.malware_score(model, data["X_val"])
        t0 = time.perf_counter()
        s_test = C.malware_score(model, data["X_test"])
        ms_per_sample = (time.perf_counter() - t0) * 1000.0 / len(data["y_test"])

        from sklearn.metrics import roc_auc_score
        print(f"      done in {train_s:7.1f} s | latency {ms_per_sample:.4f} ms/sample | "
              f"val AUC {roc_auc_score(data['y_val'], s_val):.4f}", flush=True)
        fitted[name] = model
        scores[name] = (s_val, s_test)
        timing[name] = {"train_seconds": train_s, "ms_per_sample": ms_per_sample}
    return fitted, scores, timing


def main(argv=None):
    p = argparse.ArgumentParser(description="Step 5: train the five malware-detection models.")
    p.add_argument("--mode", choices=["ember", "synthetic"], default="ember",
                   help="ember = real EMBER-2018 v2 data; synthetic = code smoke-test only")
    p.add_argument("--data-dir", default="data/ember2018",
                   help="folder holding X_train.dat, y_train.dat, X_test.dat, y_test.dat")
    p.add_argument("--profile", choices=list(C.PROFILES), default="quick")
    p.add_argument("--n-train", type=int, default=None, help="override balanced training rows")
    p.add_argument("--n-test", type=int, default=None, help="override test rows")
    p.add_argument("--models", nargs="+", choices=C.MODEL_ORDER, default=C.MODEL_ORDER)
    p.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    p.add_argument("--out", default="results")
    args = p.parse_args(argv)

    out = Path(args.out)
    (out / "models").mkdir(parents=True, exist_ok=True)

    try:
        data, prof = load_data(args)
    except FileNotFoundError as e:
        sys.exit(str(e))
    print(f"profile={args.profile} mode={args.mode} seed={args.seed} | "
          f"FIT {len(data['y_fit']):,}  VAL {len(data['y_val']):,}  TEST {len(data['y_test']):,} "
          f"(test malware share {data['y_test'].mean():.1%}) | trees={prof['trees']}")

    models = {k: v for k, v in build_models(prof["trees"], args.seed).items() if k in args.models}
    fitted, scores, timing = train_all(models, data)

    for name, model in fitted.items():
        joblib.dump(model, out / "models" / f"{name}.joblib")

    np.savez(out / "scores.npz", y_val=data["y_val"], y_test=data["y_test"],
             **{f"val_{k}": v[0] for k, v in scores.items()},
             **{f"test_{k}": v[1] for k, v in scores.items()})
    np.savez(out / "data_eval.npz", X_val=data["X_val"], y_val=data["y_val"],
             X_test=data["X_test"], y_test=data["y_test"])

    C.write_json(out / "train_meta.json", {
        "mode": args.mode,
        "profile": args.profile,
        "seed": args.seed,
        "data_dir": str(args.data_dir) if args.mode == "ember" else None,
        "trees": prof["trees"],
        "sizes": {"n_train_balanced": int(len(data["y_fit"]) + len(data["y_val"])),
                  "n_fit": int(len(data["y_fit"])), "n_val": int(len(data["y_val"])),
                  "n_test": int(len(data["y_test"])),
                  "test_malware": int(data["y_test"].sum()),
                  "test_benign": int((data["y_test"] == 0).sum())},
        "models": list(fitted),
        "timing": timing,
        "library_versions": C.library_versions(),
    })
    print(f"\nSaved models, scores.npz, data_eval.npz and train_meta.json to {out}/")
    if args.mode == "synthetic":
        print(C.SYNTHETIC_WARNING)


if __name__ == "__main__":
    main()
