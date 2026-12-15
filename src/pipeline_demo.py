"""
pipeline_demo.py - Methodology Phase 3, Step 10: online detect-and-quarantine pipeline.

Flow (exactly as in Figure 1):

    Input --> [scan mode only] EMBER PEFeatureExtractor (static; file never executed)
          --> ML scorer (best_model) --> Policy engine --> action
          --> explanation (BLOCK/REVIEW only) + audit log

    In replay mode the stored feature vector bypasses extraction and goes straight to
    the scorer.

Policy (thresholds validated in Step 6 on VALIDATION data):
    score >= T_block            -> BLOCK   (validated 1% FPR)
    T_review <= score < T_block -> REVIEW  (validated 5% FPR)
    else                        -> ALLOW

Actions:
    BLOCK  -> scan mode with --quarantine: move to quarantine/<sha256>.bin (read-only,
              non-executable) + quarantine/manifest.jsonl. Replay mode: logged only.
    REVIEW -> appended to review_queue.jsonl (analyst queue; nothing is executed, no sandbox)
    ALLOW  -> pass through
    Every decision -> one JSON line in audit_log.jsonl.

Modes:
    python src/pipeline_demo.py replay --results results --n 25 --delay 0.5
    python src/pipeline_demo.py scan samples/ --quarantine      (needs the ember env)

SAFETY: this program never executes, opens with a shell, or downloads any file. Scan
mode only reads the file's bytes and parses the PE structure statically.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

import common as C

BLOCK, REVIEW, ALLOW = "BLOCK", "REVIEW", "ALLOW"
ANSI = {BLOCK: "\033[91m", REVIEW: "\033[93m", ALLOW: "\033[92m",
        "bold": "\033[1m", "dim": "\033[2m", "reset": "\033[0m"}
FEATURE_NAMES = C.feature_names()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def append_jsonl(path: Path, record: dict) -> None:
    """Append one JSON object as one line (JSON Lines)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=C._json_default) + "\n")


class PolicyEngine:
    # Methodology Step 10: detect-and-quarantine pipeline (scorer + policy engine)
    """ML scorer + policy engine + explanation + audit for the online pipeline.

    Loads best_model from summary.json (or the --model override) and that model's
    T_block / T_review from thresholds.json. Both files come from evaluate.py, i.e.
    from VALIDATION data only.
    """

    def __init__(self, results: str | Path, model: str | None = None,
                 log_dir: str | Path | None = None, quarantine_dir: str | Path = "quarantine"):
        res = Path(results)
        for f in ("summary.json", "thresholds.json"):
            if not (res / f).exists():
                sys.exit(f"{res / f} not found - run src/train.py and src/evaluate.py first.")
        summary = C.read_json(res / "summary.json")
        thresholds = C.read_json(res / "thresholds.json")

        self.mode = summary["mode"]
        self.model_name = model or summary["best_model"]
        if self.model_name not in thresholds:
            sys.exit(f"No thresholds for model '{self.model_name}' in thresholds.json "
                     f"(available: {', '.join(thresholds)})")
        self.t_block = float(thresholds[self.model_name]["block"])
        self.t_review = float(thresholds[self.model_name]["review"])
        self._check_versions(res)
        try:
            self.model = joblib.load(res / "models" / f"{self.model_name}.joblib")
        except Exception as e:  # pickles are tied to library versions
            sys.exit(f"Could not load model '{self.model_name}': {e!r}\n"
                     "joblib models must be loaded with the same numpy / scikit-learn / "
                     "LightGBM / XGBoost versions they were trained with (see README, "
                     "'Scan mode and library versions').")

        self.log_dir = Path(log_dir) if log_dir else res
        self.audit_path = self.log_dir / "audit_log.jsonl"
        self.review_path = self.log_dir / "review_queue.jsonl"
        self.quarantine_dir = Path(quarantine_dir)

    @staticmethod
    def _check_versions(res: Path) -> None:
        """Warn when the model libraries differ from the ones used for training."""
        meta_p = res / "train_meta.json"
        if not meta_p.exists():
            return
        trained = C.read_json(meta_p).get("library_versions", {})
        now = C.library_versions()
        diff = [f"{k}: trained {trained[k]} / now {now.get(k)}"
                for k in ("numpy", "scikit-learn", "lightgbm", "xgboost")
                if trained.get(k) and now.get(k) and trained[k] != now[k]]
        if diff:
            print("WARNING: library versions differ from training -> model loading may fail "
                  "or behave differently:\n  " + "\n  ".join(diff))

    # ------------------------------------------------------------------ scoring
    def score(self, x: np.ndarray) -> float:
        """ML scorer: P(malware) of one 2,381-d feature vector (NaN/inf -> 0, Step 4)."""
        x = C.sanitize(np.asarray(x, dtype=np.float32).reshape(1, -1))
        return float(C.malware_score(self.model, x)[0])

    def decide(self, x: np.ndarray) -> tuple[float, str]:
        # Methodology Step 10: policy engine (BLOCK / REVIEW / ALLOW)
        """Return (score, action):
            score >= T_block            -> BLOCK   (validated 1% FPR)
            T_review <= score < T_block -> REVIEW  (validated 5% FPR)
            else                        -> ALLOW
        """
        s = self.score(x)
        if s >= self.t_block:
            return s, BLOCK
        if s >= self.t_review:
            return s, REVIEW
        return s, ALLOW

    # ------------------------------------------------------------- explanation
    def explain(self, x: np.ndarray, action: str) -> list[dict]:
        # Methodology Step 10: explanation (after the decision, BLOCK/REVIEW only)
        """Top-3 features pushing the score towards malware (largest positive SHAP).

        Runs AFTER the decision and ONLY for BLOCK and REVIEW (ALLOW returns []).
        Uses exact TreeSHAP built into LightGBM (pred_contrib) or XGBoost
        (pred_contribs); the last column (bias) is dropped. Models without TreeSHAP
        (LR, RF, MLP) return an empty list. Values are in log-odds units.
        """
        if action not in (BLOCK, REVIEW):
            return []
        x = C.sanitize(np.asarray(x, dtype=np.float32).reshape(1, -1))
        if self.model_name == "lightgbm":
            contrib = np.asarray(self.model.booster_.predict(x, pred_contrib=True))[0, :-1]
        elif self.model_name == "xgboost":
            import xgboost as xgb
            contrib = self.model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0, :-1]
        else:
            return []
        order = [i for i in np.argsort(contrib)[::-1][:3] if contrib[i] > 0]
        return [{"feature": FEATURE_NAMES[i], "index": int(i),
                 "group": C.feature_group_of(i), "shap": float(contrib[i])} for i in order]

    # ------------------------------------------------------------------ actions
    def audit(self, record: dict) -> None:
        # Methodology Step 10: audit log (one JSON line per decision)
        """Append one JSON line to audit_log.jsonl (UTC timestamp, model, score, action,
        reasons, and file + sha256 or the sample index)."""
        append_jsonl(self.audit_path, {"timestamp_utc": utc_now(), **record})

    def queue_for_review(self, record: dict) -> None:
        # Methodology Step 10: REVIEW -> analyst queue (nothing executed, no sandbox)
        """Append a REVIEW decision to review_queue.jsonl for a human analyst."""
        append_jsonl(self.review_path, {"timestamp_utc": utc_now(), **record})

    def quarantine(self, path: Path, sha256: str) -> Path:
        # Methodology Step 10: BLOCK -> quarantine (scan mode with --quarantine only)
        """Move the file to quarantine/<sha256>.bin, make it read-only and
        non-executable, and append (sha256, original path, timestamp) to
        quarantine/manifest.jsonl. The file is never opened for execution.
        """
        self.quarantine_dir.mkdir(parents=True, exist_ok=True)
        dest = self.quarantine_dir / f"{sha256}.bin"   # .bin: no executable association
        if dest.exists():
            # identical bytes are already quarantined -> just remove this copy
            os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
            os.remove(path)
        else:
            shutil.move(str(path), str(dest))
        # read-only, no execute bits (on Windows this sets the read-only attribute)
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        append_jsonl(self.quarantine_dir / "manifest.jsonl", {
            "sha256": sha256, "original_path": str(Path(path).resolve()),
            "quarantined_as": str(dest.resolve()), "timestamp_utc": utc_now(),
            "model": self.model_name})
        return dest

    def process(self, x: np.ndarray, source: dict, file_path: Path | None = None,
                do_quarantine: bool = False) -> dict:
        # Methodology Step 10: full flow scorer -> policy -> action -> explanation + audit
        """Run one input through the whole pipeline and return its audit record.

        Order: score + decide -> explain (BLOCK/REVIEW only) -> action
        (quarantine / review queue / allow) -> audit.
        """
        score, action = self.decide(x)
        reasons = self.explain(x, action)
        record = {"mode": self.mode, "model": self.model_name, "score": score,
                  "action": action, "T_block": self.t_block, "T_review": self.t_review,
                  "reasons": reasons, **source}
        if action == BLOCK:
            if do_quarantine and file_path is not None:
                record["quarantined_as"] = str(self.quarantine(file_path, source["sha256"]))
                record["outcome"] = "quarantined"
            else:
                record["outcome"] = "blocked (logged only)"
        elif action == REVIEW:
            self.queue_for_review(record)
            record["outcome"] = "queued for analyst review"
        else:
            record["outcome"] = "allowed"
        self.audit(record)
        return record


# =============================================================================
# Console output helpers
# =============================================================================
def paint(text: str, key: str, color: bool) -> str:
    return f"{ANSI[key]}{text}{ANSI['reset']}" if color else text


def fmt_reasons(reasons: list[dict]) -> str:
    """Format reasons as group:feature(+shap), e.g. Imports:#144(+0.84)."""
    return ", ".join(f"{r['group']}:#{r['feature'].split('#')[1]}({r['shap']:+.2f})"
                     for r in reasons)


def print_banner(engine: PolicyEngine, title: str, color: bool) -> None:
    print(paint("=" * 78, "bold", color))
    print(paint(f" {title}", "bold", color))
    print(f" model     : {C.MODEL_LABELS.get(engine.model_name, engine.model_name)}"
          f" ({engine.model_name})")
    print(f" T_block   : {engine.t_block:.6f}   (validated 1% FPR)  score >= T_block -> BLOCK")
    print(f" T_review  : {engine.t_review:.6f}   (validated 5% FPR)  -> REVIEW, else ALLOW")
    print(f" audit log : {engine.audit_path}")
    print(f" review q. : {engine.review_path}")
    print(paint("=" * 78, "bold", color))
    if engine.mode == "synthetic":
        print(paint(C.SYNTHETIC_WARNING, BLOCK, color))


def enable_windows_ansi() -> None:
    """Turn on ANSI colour handling in the classic Windows console."""
    if os.name == "nt":
        os.system("")


# =============================================================================
# Modes
# =============================================================================
def run_replay(args) -> None:
    # Methodology Step 10: replay mode (stored vectors bypass feature extraction)
    """Stream random held-out TEST vectors from data_eval.npz through the pipeline.

    No malware binaries are needed: the stored EMBER feature vector goes straight to
    the scorer. BLOCK is logged only (there is no file to quarantine).
    """
    engine = PolicyEngine(args.results, args.model, args.log_dir)
    color = not args.no_color
    with np.load(Path(args.results) / "data_eval.npz") as z:
        X, y = z["X_test"], z["y_test"].astype(int)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(len(y), size=min(args.n, len(y)), replace=False)

    print_banner(engine, f"REPLAY: {len(idx)} random held-out test vectors "
                         f"(seed {args.seed})", color)
    actions, tally = Counter(), Counter()
    for k, i in enumerate(idx, 1):
        label = int(y[i])
        rec = engine.process(X[i], source={"source": "replay", "sample_index": int(i),
                                           "true_label": label})
        a = rec["action"]
        flagged = a == BLOCK
        verdict = ("TP caught" if flagged else "FN missed") if label == 1 else \
                  ("FP false alarm" if flagged else "TN")
        actions[a] += 1
        tally[verdict.split()[0]] += 1
        line = (f"[{k:>3}/{len(idx)}] idx {int(i):>6}  "
                f"{'malware' if label else 'benign ':<7}  score {rec['score']:.4f}  "
                f"{paint(f'{a:<6}', a, color)}  {verdict:<14}")
        if rec["reasons"]:
            line += "  " + fmt_reasons(rec["reasons"])
        print(line, flush=True)
        if args.delay:
            time.sleep(args.delay)

    tp, fp, tn, fn = (tally[k] for k in ("TP", "FP", "TN", "FN"))
    print(paint("-" * 78, "bold", color))
    print(" actions : " + "  ".join(paint(f"{a} {actions[a]}", a, color)
                                     for a in (BLOCK, REVIEW, ALLOW)))
    print(f" tally   : TP {tp}  FP {fp}  TN {tn}  FN {fn}   (flagged = BLOCK)")
    dr = f"{tp / (tp + fn):.1%}" if (tp + fn) else "n/a (no malware sampled)"
    far = f"{fp / (fp + tn):.1%}" if (fp + tn) else "n/a (no benign sampled)"
    print(f" detection rate {dr}   false-alarm rate {far}")
    print(f" audit -> {engine.audit_path}   review queue -> {engine.review_path}")
    if engine.mode == "synthetic":
        print(paint(C.SYNTHETIC_WARNING, BLOCK, color))


def iter_files(target: Path, skip_dir: Path):
    """Yield regular files under target (or target itself), skipping the quarantine dir."""
    if target.is_file():
        yield target
        return
    skip = skip_dir.resolve()
    for p in sorted(target.rglob("*")):
        if p.is_file() and not p.is_symlink() and skip not in p.resolve().parents:
            yield p


# Code run by the ember-env interpreter (python -I -c ...) when ember is not importable in
# this environment. It only READS each file and parses it statically with ember/LIEF.
_EMBER_WORKER = r'''
import json, sys
import lief
import numpy as np
from ember.features import PEFeatureExtractor
out_npy, out_json = sys.argv[1], sys.argv[2]
paths = json.loads(sys.stdin.read())
ex = PEFeatureExtractor(feature_version=2, print_feature_warning=False)
X = np.zeros((len(paths), ex.dim), dtype=np.float32)
errors = []
for i, p in enumerate(paths):
    try:
        with open(p, "rb") as f:                 # read only - never executed
            bytez = f.read()
        if not lief.is_pe(list(bytez)):          # "MZ" but not a valid PE -> skip
            errors.append("not a valid PE (LIEF)")
            continue
        X[i] = ex.feature_vector(bytez)
        errors.append(None)
    except Exception as e:                       # malformed PE -> reported, skipped
        errors.append(type(e).__name__)
np.save(out_npy, X)
with open(out_json, "w") as f:
    json.dump(errors, f)
'''


class EmberFeatureExtractor:
    # Methodology Step 10: feature extraction (EMBER PEFeatureExtractor, static, never executed)
    """EMBER v2 PEFeatureExtractor, either in-process or in the separate ember-env.

    ember needs scikit-learn < 1.2 and LIEF 0.12 (Python <= 3.11), while the trained
    models need the main environment's libraries (XGBoost 3.x needs Python >= 3.12), so
    they cannot share one interpreter. If `import ember` fails here, extraction runs
    in ember-env's Python as a subprocess (the same setup that vectorised the EMBER
    training data), and only the 2,381-d vectors come back. Scoring stays in this process.
    """

    def __init__(self, ember_python: str | None):
        self.python = None
        try:  # lazy import: ember (+ LIEF) is not part of requirements.txt
            from ember.features import PEFeatureExtractor
            self._inproc = PEFeatureExtractor(feature_version=2)
            self.where = "in-process"
            return
        except ImportError:
            self._inproc = None
        self.python = find_ember_python(ember_python)
        if self.python is None:
            sys.exit("Scan mode needs ember's PEFeatureExtractor, which is not installed in "
                     "this environment, and no ember-env Python was found.\nCreate ember-env "
                     "as in README.md ('Vectorising EMBER') or pass --ember-python "
                     "PATH\\TO\\ember-env\\Scripts\\python.exe.\n"
                     "Replay mode works without it: python src/pipeline_demo.py replay")
        self.where = f"ember-env subprocess ({self.python})"

    def extract_many(self, paths: list[Path]) -> list[tuple[np.ndarray | None, str | None]]:
        """Return [(vector or None, error name or None)] for each path, in order."""
        if self._inproc is not None:
            import lief
            out = []
            for p in paths:
                try:
                    bytez = p.read_bytes()               # read only - never executed
                    if not lief.is_pe(list(bytez)):      # "MZ" but not a valid PE -> skip
                        out.append((None, "not a valid PE (LIEF)"))
                        continue
                    out.append((np.asarray(self._inproc.feature_vector(bytez),
                                           dtype=np.float32), None))
                except Exception as e:
                    out.append((None, type(e).__name__))
            return out
        import subprocess
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            npy, js = Path(tmp) / "X.npy", Path(tmp) / "errors.json"
            # -I = isolated mode: ignores PYTHONPATH and the current folder's modules
            r = subprocess.run([self.python, "-I", "-c", _EMBER_WORKER, str(npy), str(js)],
                               input=json.dumps([str(p.resolve()) for p in paths]),
                               capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit(f"ember-env feature extraction failed:\n{r.stderr[-2000:]}")
            X = np.load(npy)
            errors = json.loads(js.read_text())
        return [(None, e) if e else (X[i], None) for i, e in enumerate(errors)]


def find_ember_python(explicit: str | None) -> str | None:
    """Locate ember-env's interpreter: --ember-python, $EMBER_PYTHON, or an `ember-env`
    folder next to / inside the project folder."""
    root = Path(__file__).resolve().parents[1]               # malware-detector/
    candidates = [explicit, os.environ.get("EMBER_PYTHON")]
    for base in (root.parent / "ember-env", root / "ember-env"):
        candidates += [base / "Scripts" / "python.exe", base / "bin" / "python"]
    for c in candidates:
        if c and Path(c).is_file():
            return str(Path(c))
    return None


def run_scan(args) -> None:
    # Methodology Step 10: scan mode (static EMBER feature extraction, never executed)
    """Scan a PE file or a folder: SHA-256 -> EMBER features -> score -> decide ->
    explain -> quarantine / queue / allow -> audit. Non-PE files are skipped. No file
    is ever executed; ember/LIEF only parse the bytes."""
    target = Path(args.target)
    if not target.exists():
        sys.exit(f"{target} does not exist")
    engine = PolicyEngine(args.results, args.model, args.log_dir, args.quarantine_dir)
    color = not args.no_color
    extractor = EmberFeatureExtractor(args.ember_python)
    print_banner(engine, f"SCAN: {target}  (quarantine "
                         f"{'ON -> ' + str(engine.quarantine_dir) if args.quarantine else 'OFF'})",
                 color)
    print(f" extractor : EMBER PEFeatureExtractor v2, {extractor.where}\n")

    # 1) read bytes, skip non-PE files, hash the rest (nothing is executed)
    actions, skipped, pe_files = Counter(), 0, []
    for f in iter_files(target, engine.quarantine_dir):
        try:
            bytez = f.read_bytes()                   # read only - never executed
        except OSError as e:                         # e.g. locked/removed by antivirus
            print(paint(f"  skip (cannot read: {e.__class__.__name__}, possibly locked by "
                        f"antivirus): {f}", "dim", color))
            skipped += 1
            continue
        if bytez[:2] != b"MZ":
            print(paint(f"  skip (not a PE file): {f}", "dim", color))
            skipped += 1
            continue
        pe_files.append((f, hashlib.sha256(bytez).hexdigest()))

    # 2) static EMBER feature extraction, then 3) score -> policy -> action -> audit
    features = extractor.extract_many([f for f, _ in pe_files])
    for (f, sha), (x, err) in zip(pe_files, features):
        if err is not None:                          # malformed PE: skip gracefully
            print(paint(f"  skip (feature extraction failed: {err}): {f}", "dim", color))
            skipped += 1
            continue
        rec = engine.process(x, source={"source": "scan", "file": str(f.resolve()),
                                        "sha256": sha},
                             file_path=f, do_quarantine=args.quarantine)
        a = rec["action"]
        actions[a] += 1
        line = (f"{paint(f'{a:<6}', a, color)} score {rec['score']:.4f}  {sha[:12]}  "
                f"{f.name}  -> {rec['outcome']}")
        if rec["reasons"]:
            line += "\n         reasons: " + fmt_reasons(rec["reasons"])
        print(line, flush=True)
    print(paint("-" * 78, "bold", color))
    print(" actions : " + "  ".join(paint(f"{a} {actions[a]}", a, color)
                                     for a in (BLOCK, REVIEW, ALLOW))
          + f"   skipped {skipped}")
    print(f" audit -> {engine.audit_path}   review queue -> {engine.review_path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Step 10: online detect-and-quarantine pipeline.")
    common_args = argparse.ArgumentParser(add_help=False)
    common_args.add_argument("--results", default="results")
    common_args.add_argument("--model", default=None, choices=C.MODEL_ORDER,
                             help="override best_model from summary.json")
    common_args.add_argument("--log-dir", default=None,
                             help="folder for audit_log.jsonl / review_queue.jsonl "
                                  "(default: the results folder)")
    common_args.add_argument("--no-color", action="store_true", help="disable ANSI colours")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("replay", parents=[common_args],
                       help="stream held-out test vectors (no binaries needed)")
    r.add_argument("--n", type=int, default=25)
    r.add_argument("--delay", type=float, default=0.0, help="seconds between samples")
    r.add_argument("--seed", type=int, default=7)

    s = sub.add_parser("scan", parents=[common_args],
                       help="statically scan a PE file or folder (needs ember)")
    s.add_argument("target", help="file or folder to scan")
    s.add_argument("--quarantine", action="store_true", help="move BLOCKed files to quarantine")
    s.add_argument("--quarantine-dir", default="quarantine")
    s.add_argument("--ember-python", default=None,
                   help="ember-env interpreter used for feature extraction when ember is not "
                        "importable here (default: $EMBER_PYTHON or ../ember-env, auto-detected)")

    args = p.parse_args(argv)
    if not args.no_color:
        enable_windows_ansi()
    run_replay(args) if args.cmd == "replay" else run_scan(args)


if __name__ == "__main__":
    main()
