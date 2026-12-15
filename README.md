# Machine Learning-Based Detection of Malicious Windows Executables
### A Low-False-Positive, Explainable Static-Analysis Pipeline (SEC3044 group assignment)

This project trains five classifiers on **EMBER-2018 (feature version 2)** static features of
Windows PE files. It fixes **operating thresholds on validation data** (BLOCK at a validated 1%
false-positive rate, REVIEW at 5%) and selects the best model **on validation data only**. It
then evaluates every model on the **later-period EMBER test set** and adds an explainability
and robustness analysis: TreeSHAP, a check of how well four importance measures agree,
feature-group ablation and a Gaussian noise probe. Finally, it deploys the selected model as
a **detect-and-quarantine security mechanism** with explanations and an audit log.

> **Safety.** The project never downloads or runs malware. Files are only read and parsed
> statically. Replay mode, the default demo, needs no binaries at all.

---

## 1. Methodology: 3 phases, 10 steps

Every function that implements a step starts with a comment such as
`# Methodology Step 6: operating thresholds`, so the code can be matched to the report.

| Phase | Step | File → function(s) | Output |
|---|---|---|---|
| 1 Data preparation | 1 Dataset acquisition | `common.py` → `load_ember_memmaps()`, `load_bodmas()` | read-only memmaps of `X_/y_train.dat`, `X_/y_test.dat`; optional BODMAS arrays |
| | 2 Feature representation | `common.py` → `EMBER_V2_GROUPS`, `group_slices()`, `feature_names()`, `feature_group_of()` | 2,381-d layout of 9 groups, used everywhere |
| | 3 Sampling & splitting | `common.py` → `sample_and_split()`, `make_synthetic_pool()`, `PROFILES`; `train.py` → `load_data()` | FIT 80% / VALIDATION 20% of a balanced subsample; random TEST sample |
| | 4 Pre-processing | `common.py` → `sanitize()`, `clip10()`, `make_scaled_pipeline()` | NaN/inf→0 (all models); StandardScaler→clip[-10,10] (LR, MLP only) |
| 2 Model development & evaluation | 5 Model training | `train.py` → `build_models()`, `train_all()` | `results/models/*.joblib`, `scores.npz`, `data_eval.npz`, `train_meta.json` |
| | 6 Operating thresholds | `evaluate.py` → `compute_thresholds()`; `common.py` → `threshold_at_fpr()` | `results/thresholds.json` |
| | 7 Model selection | `evaluate.py` → `select_best_model()` | `best_model` and `selection_rule` in `summary.json` |
| | 8 Performance evaluation | `evaluate.py` → `evaluate_test()`, `evaluate_bodmas()`, `fig2_roc()`, `fig3_auc_vs_lowfpr()`, `fig4_confusion()`, `fig5_val_vs_test()` | Tables 4, 5 (+ BODMAS), Figures 2–5 |
| | 9 Explainability & robustness | `evaluate.py` → `explainability()`, `lightgbm_treeshap()`, `group_ablation()`, `noise_probe()` | Figures 6–10, `summary.json` |
| 3 Deployment | 10 Detect-and-quarantine pipeline | `pipeline_demo.py` → `PolicyEngine` (`decide()`, `explain()`, `audit()`, `queue_for_review()`, `quarantine()`, `process()`), `run_replay()`, `run_scan()` | `results/audit_log.jsonl`, `results/review_queue.jsonl`, `quarantine/` |
| | Figure 1 | `make_architecture.py` → `draw()` | `results/figures/fig1_architecture.png` |

```
malware-detector/
├── src/common.py              Steps 1–4: data loading, feature layout, preprocessing helpers, metrics, plot style
├── src/train.py               Step 5: train the 5 models, save models + scores
├── src/evaluate.py            Steps 6–9: thresholds, model selection, evaluation, explainability, robustness
├── src/pipeline_demo.py       Step 10: online detect-and-quarantine pipeline (live demo)
├── src/make_architecture.py   Figure 1: system workflow diagram
├── src/make_test_samples.py   harmless test PEs that exercise BLOCK / REVIEW in scan mode
├── data/                      EMBER-2018 / BODMAS (git-ignored)
├── samples/                   benign Windows .exe files for scan mode (git-ignored)
├── results/                   models/, figures/, tables/, scores.npz, data_eval.npz, thresholds.json, summary.json
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 2. Setup (Python 3.10+)

```bash
cd malware-detector
python -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

All commands below are run from the `malware-detector/` folder.

## 3. Getting EMBER-2018

Download `https://ember.elastic.co/ember_dataset_2018_2.tar.bz2` (about 1.7 GB) and extract
it into `data/` so that the JSONL files end up in `data/ember2018/`:

```bash
mkdir -p data
tar -xjf ember_dataset_2018_2.tar.bz2 -C data/      # creates data/ember2018/*.jsonl
```

The archive contains only **feature JSON**. There are no executables.

## 4. Vectorising EMBER (separate `ember-env` environment, done ONCE)

The official `ember` package cannot run in the main environment. Its feature code passes a
single string to scikit-learn's `FeatureHasher`, which **scikit-learn >= 1.2 rejects**
(`ValueError: Samples can not be a single string`). It therefore needs scikit-learn 1.1.3,
which in turn needs Python <= 3.11. This setup was tested on Windows 11 and needs no conda or
compiler (run it from the folder that contains `malware-detector/`):

```bash
pip install uv                                   # small tool that can download Python 3.10
uv python install 3.10
uv venv --python 3.10 ember-env
uv pip install --python ember-env/Scripts/python.exe "scikit-learn==1.1.3" "numpy==1.23.5" "pandas==2.2.3" tqdm "lightgbm==4.5.0" "lief==0.12.3" "ember @ git+https://github.com/elastic/ember.git"
```

Then vectorise. On Windows, use a script with a `__main__` guard, because ember uses
`multiprocessing`:

```python
# vectorize_ember.py  ->  ember-env/Scripts/python vectorize_ember.py malware-detector/data/ember2018
import sys
if __name__ == "__main__":
    import ember
    ember.create_vectorized_features(sys.argv[1], feature_version=2)
```

This writes `X_train.dat`, `y_train.dat`, `X_test.dat` and `y_test.dat` (about 10.5 GB in
total) into `data/ember2018/`. EMBER-2018 has **800,000 training rows** (600,000 labelled +
200,000 unlabelled with y = -1) and **200,000 test rows**. Training never imports `ember`:
`train.py` reads these files with `np.memmap` and loads only the sampled rows into RAM.

* **Why LIEF 0.12.3 and not 0.9.0:** vectorising only converts the *stored JSON* features
  (`process_raw_features`). LIEF is never called, so the vectors are the same with any LIEF
  version, and ember prints a harmless "lief version 0.9.0 expected" warning. LIEF 0.9.0
  exists only as a source archive that needs CMake and a C++ compiler, whereas 0.12.3 has
  prebuilt wheels. LIEF *does* matter when parsing real `.exe` files in scan mode (see below).
* **Why numpy 1.23.5:** ember's raw-byte code (used by scan mode) calls `np.int`, which numpy
  removed in 1.24.
* Keep `ember-env` **next to** the `malware-detector/` folder (`../ember-env`). Scan mode
  finds it there automatically.
* Sanity check (done for this project): the official `ember_model_2018.txt` from the archive
  scored a test ROC-AUC of **0.9967** on a 20,000-row sample of the new `X_test.dat`,
  matching the published EMBER-2018 benchmark.

## 5. Optional: BODMAS (unseen-dataset transfer test)

Download `bodmas.npz` from the Google Drive folder linked at
<https://whyisyoung.github.io/BODMAS/> into `data/`. It holds arrays `X` (N × 2,381, the
same EMBER v2 layout) and `y` (0 = benign, 1 = malware). It is used **only** as a transfer
test in Step 8: never for training, thresholds or model selection.

---

## 6. Run commands

```bash
# Step 1-5: train the five models (report setting = quick profile)
python src/train.py --mode ember --data-dir data/ember2018 --profile quick

# Step 6-9: thresholds, model selection, evaluation, explainability, robustness
python src/evaluate.py --results results                      # add: --bodmas data/bodmas.npz

# Figure 1: architecture diagram
python src/make_architecture.py

# Step 10: live demo - replay held-out test vectors (no binaries needed)
python src/pipeline_demo.py replay --results results --n 25 --delay 0.5

# Step 10: scan real files in the main .venv (uses ../ember-env for feature extraction)
python src/make_test_samples.py                 # (re)create the 2 harmless test files
python src/pipeline_demo.py scan samples/ --quarantine
```

Useful options:

| Script | Options |
|---|---|
| `train.py` | `--mode {ember,synthetic}` `--data-dir` `--profile {smoke,quick,full}` `--n-train` `--n-test` `--models ...` `--seed 42` `--out results` |
| `evaluate.py` | `--results` `--bodmas PATH` `--bodmas-n 20000` `--seed 42` |
| `pipeline_demo.py replay` | `--n 25` `--delay 0.5` `--seed 7` `--model NAME` (override best_model) `--log-dir` `--no-color` |
| `pipeline_demo.py scan` | `TARGET` (file or folder) `--quarantine` `--quarantine-dir quarantine` `--ember-python PATH` `--model` `--log-dir` `--no-color` |

**Code smoke test without EMBER** (prints loud warnings; the numbers are **not** results):

```bash
python src/train.py --mode synthetic --profile smoke
python src/evaluate.py --results results
python src/make_architecture.py
python src/pipeline_demo.py replay --results results --n 25 --delay 0.5
```

### Scan mode and library versions

Scan mode needs two things that cannot live in one Python environment:

| Needs | Constraint |
|---|---|
| ember's `PEFeatureExtractor` | scikit-learn < 1.2, numpy < 1.24, LIEF 0.12.3 → Python ≤ 3.11 (`ember-env`) |
| the trained models (`results/models/*.joblib`) | pickles load only with the libraries that trained them; XGBoost 3.x needs Python ≥ 3.12 (`.venv`) |

So **run scan mode from the main `.venv`**. If `import ember` fails there, `pipeline_demo.py`
runs **only the feature-extraction step** in `ember-env`'s Python as a subprocess (isolated
mode, `python -I`). It sends the file paths and gets back the 2,381-d vectors; scoring,
policy, explanation, quarantine and audit all stay in `.venv`. The extractor is therefore
the same ember setup that vectorised the training data. The banner shows which extractor
was used. `ember-env` is found automatically at `../ember-env`, or set `--ember-python PATH`
or the `EMBER_PYTHON` environment variable.

Files are only **read** and parsed; nothing is executed. Files that do not start with `MZ`,
or that LIEF cannot parse as a PE, are skipped. **Replay mode has none of these
requirements.**

### Samples folder

`samples/` should contain two kinds of files:

* **Benign Windows executables:** copies of `C:\Windows\System32\notepad.exe`, `calc.exe`,
  `cmd.exe`, `ping.exe`, `whoami.exe`. The model ALLOWs them (scores 0.004–0.034).
* **Two harmless test files** from `python src/make_test_samples.py`:

  | File | Score (quick-profile XGBoost) | Action |
  |---|---|---|
  | `demo_block_test.exe` | 0.991 | BLOCK → quarantine |
  | `demo_review_test.exe` | 0.705 | REVIEW → analyst queue |

  These are valid PE files whose entry point is a single `ret` instruction: no imports, no
  payload, nothing they could do if run. Their *static* traits (no resources, no signature,
  no imports, an unusual header, high-entropy filler) resemble packed or stripped
  software, so they exercise the BLOCK and REVIEW paths without real malware. They are
  **test files**, like the EICAR antivirus test file, and must be presented as such.

Files are read and parsed but **never executed**. Non-PE files are skipped. With
`--quarantine`, BLOCKed files are **moved** to `quarantine/<sha256>.bin` (read-only, `.bin`
so nothing can launch them) and logged in `quarantine/manifest.jsonl`. Re-run
`make_test_samples.py` before each demo to recreate the quarantined test file. **Scan
copies, not originals.**

> Note: Microsoft Defender may treat similar hand-built test PEs as suspicious. During
> development it flagged a different, read-write-execute variant as
> `TrojanDropper:Win32/Floxif!pz`, a heuristic false positive. The two files above were
> checked and were not flagged.

---

## 7. Output map (file → report item)

| File | Report item | Produced by |
|---|---|---|
| `results/figures/fig1_architecture.png` | **Figure 1**: system workflow | `make_architecture.py` |
| `results/figures/fig2_roc.png` | **Figure 2**: ROC curves + low-FPR region (log x, 0.1% / 1% lines) | `evaluate.py` Step 8 |
| `results/figures/fig3_auc_vs_lowfpr.png` | **Figure 3**: test ROC-AUC vs TPR@1% vs TPR@0.1% | Step 8 |
| `results/figures/fig4_confusion_best.png` | **Figure 4**: confusion matrix of best_model at T_block | Step 8 |
| `results/figures/fig5_val_vs_test.png` | **Figure 5**: validation (training period) vs test (later period) | Step 8 |
| `results/figures/fig6_gain_by_group.png` | **Figure 6**: LightGBM gain share by feature group | Step 9 |
| `results/figures/fig7_shap_top15.png` | **Figure 7**: top-15 features by mean \|SHAP\| | Step 9 |
| `results/figures/fig8_importance_agreement.png` | **Figure 8**: Spearman + top-20 overlap of 4 importance measures | Step 9 |
| `results/figures/fig9_group_ablation.png` | **Figure 9**: feature-group ablation (LightGBM, XGBoost) | Step 9 |
| `results/figures/fig10_noise.png` | **Figure 10**: detection rate under relative Gaussian noise | Step 9 |
| `results/tables/table4_test_metrics.csv` | **Table 4**: test metrics at 0.5 + TPR@1% / TPR@0.1% | Step 8 |
| `results/tables/table5_operating_point.csv` | **Table 5**: T_block, val/test FPR, test detection rate & precision, train s, ms/sample | Steps 6 + 8 |
| `results/tables/table_bodmas_transfer.csv` | BODMAS transfer table (optional) | Step 8 |
| `results/thresholds.json` | T_block / T_review per model | Step 6 |
| `results/summary.json` | every headline number quoted in the report | Steps 6–9 |
| `results/train_meta.json` | mode, profile, seed, sizes, training time, latency, library versions | Step 5 |
| `results/scores.npz`, `results/data_eval.npz` | validation/test scores; validation/test feature matrices | Step 5 |
| `results/audit_log.jsonl`, `results/review_queue.jsonl` | Demo evidence (audit trail, analyst queue) | Step 10 |
| `quarantine/manifest.jsonl` | Quarantine manifest (scan mode) | Step 10 |

`summary.json` contains: `mode`, `profile`, `seed`, `sizes`; `best_model` + `selection_rule`
(+ `validation_tpr_at_1pct_fpr` per model); `thresholds`; `table4_test_metrics`;
`table5_operating_point`; `drift` and `mean_val_to_test_auc_gap`; `best_model_fpr`
(target vs realised test FPR); `top_gain_group`, `top_gain_group_share`,
`gain_share_by_group`, `top_shap_feature`, `top15_shap`; `importance_agreement`
(`mean_spearman_offdiag`, `mean_top20_overlap_offdiag`, both matrices); `ablation`
(baselines + drops in pp); `noise` (curves); `bodmas_transfer` (or `null`).

---

## 8. Approximate runtime

Measured on a 6-core Windows 11 laptop (Ryzen 5 5600H, 16 GB RAM). Training scales roughly with
rows × trees; XGBoost is the slowest model.

| Profile | Rows (balanced train / test) | Trees | `train.py` | `evaluate.py` | Peak RAM |
|---|---|---|---|---|---|
| `smoke` | 4,000 / 2,000 | 150 | ≈ 40 s (measured) | ≈ 10 s (measured) | < 1 GB |
| `quick` (report) | 20,000 / 10,000 | 400 | ≈ 3.5 min (measured: XGBoost 133 s, LightGBM 40 s, RF 15 s, MLP 14 s, LR < 1 s), plus ≈ 1–3 min to read the sampled rows from the memmaps | ≈ 20 s (measured) | ≈ 2–3 GB |
| `full` | 200,000 / 50,000 | 1,000 | ≈ 1–1.5 h (estimated; XGBoost ≈ 50+ min) | ≈ 3–5 min (estimated) | ≈ 12–16 GB |

The quick timings were measured on synthetic data of the same shape; real EMBER rows can
take a little longer (Logistic Regression in particular may need more iterations).
One-off costs: downloading EMBER (1.7 GB) and vectorising it in `ember-env` (estimated 1–2 h,
single-threaded LIEF parsing of 1.1 M JSON records).

---

## 9. Method notes (read before the Q&A)

* **Thresholds and model selection use VALIDATION data only.** `compute_thresholds()` and
  `select_best_model()` receive only validation scores, so the test set cannot influence
  T_block, T_review or `best_model`.
* **The EMBER test set is the later-period hold-out.** The EMBER-2018 test files come from
  a later time window than the training files, so validation → test is a real temporal
  shift. Table 5 applies T_block **unchanged** to test data and reports the realised FPR
  against the 1% target ("threshold drift"); Figure 5 and `mean_val_to_test_auc_gap` show
  the validation → test gap.
* **Threshold rule (Step 6):** `fpr, tpr, thr = roc_curve(y_val, s_val)`;
  `ok = np.where(fpr <= target)[0]`; `t = min(thr[ok[-1]], 1.0) if len(ok) else 1.0`.
  This is the lowest threshold whose validation FPR is still ≤ target. A file is flagged
  when `score >= t`.
* **TPR@FPR, not accuracy:** benign files vastly outnumber malware in real use, so a 1%
  FPR already means many false alarms. Detection rate at a fixed low FPR is the number an
  operator actually experiences, and two models with the same AUC can differ greatly there
  (Figure 3).
* **SHAP is exact TreeSHAP** from LightGBM (`pred_contrib=True`) / XGBoost
  (`pred_contribs=True`), with the bias column dropped, so the `shap` package is not
  required. It is **cross-checked** against gain, split count and XGBoost gain (Figure 8),
  because a single importance measure can mislead. Ablation (Figure 9) then tests whether
  the important groups really matter for detection.
* **Files are never executed.** Scan mode reads bytes, computes SHA-256 and parses the PE
  structure statically with ember/LIEF. REVIEW goes to a queue for a human: there is no
  sandbox. Quarantined files are renamed to `.bin` and made read-only.
* **Synthetic numbers must never be reported.** `--mode synthetic` exists only to test the
  code. Every output records `mode`, synthetic figures carry a red "NOT REAL RESULTS"
  banner, and every script prints a warning.
* Seed 42 is used everywhere (`--seed`); replay uses its own sampling seed (`--seed 7`).

---

## 10. 15-minute live-demo script

| Time | What to do | What to say |
|---|---|---|
| 0–3 min | **Figure 1 walkthrough** (`results/figures/fig1_architecture.png`) | Offline row: data → balanced 80/20 split → 5 models → thresholds and best model chosen on validation → analysis. The dashed arrow hands best model + T_block/T_review to the online row: input → static feature extraction → scorer → policy → BLOCK/REVIEW/ALLOW → explanation + audit. |
| 3–7 min | `python src/pipeline_demo.py replay --results results --n 25 --delay 0.5` | Banner shows the model and validated thresholds. Point at red BLOCK lines and their top-3 SHAP reasons (group:feature), yellow REVIEW lines, and the final TP/FP/TN/FN tally and false-alarm rate. |
| 7–9 min | Open `results/audit_log.jsonl` and `results/review_queue.jsonl` | One JSON line per decision with UTC timestamp, model, score, action and reasons. REVIEW items also go to the analyst queue. Explanations exist only for BLOCK/REVIEW. |
| 9–11 min | `python src/make_test_samples.py` then `python src/pipeline_demo.py scan samples/ --quarantine` | Files are hashed, statically parsed and scored, never executed. The Windows programs are ALLOWed (no false alarms). The harmless test file `demo_review_test.exe` goes to REVIEW and `demo_block_test.exe` is BLOCKed and moved to `quarantine/` (show `manifest.jsonl`). Say clearly that these two are synthetic test files, not malware. Replay is the evidence of real malware detection. |
| 11–15 min | Show **Figures 2, 5, 8, 9** | Fig 2: the low-FPR region is where models differ. Fig 5: validation → later test drift. Fig 8: importance measures agree (mean Spearman / top-20 overlap). Fig 9: which feature groups detection really depends on. |

**Likely Q&A topics**

1. *How is T_block chosen?* The lowest validation ROC threshold whose FPR ≤ 1% (exact
   rule above). T_review uses 5% and is capped at T_block.
2. *Why validation-only selection?* Choosing thresholds or the model on test data leaks
   information and overstates performance. The test set stays an honest later-period
   estimate.
3. *Why TPR@FPR instead of accuracy?* Base rates and false-alarm cost: see the method notes
   and Figure 3.
4. *Why is SHAP cross-checked?* A single explanation method can be unstable or misleading.
   Agreement between SHAP, gain, split count and a second model (Figure 8) plus ablation
   (Figure 9) shows the explanations are consistent and tied to real detection behaviour.
