"""
make_architecture.py - Figure 1: system workflow diagram.

Draws results/figures/fig1_architecture.png (200 dpi) with matplotlib. The diagram
mirrors the code exactly:
    top row (blue)    = OFFLINE TRAINING & EVALUATION  -> common.py, train.py, evaluate.py
    bottom row (orange) = ONLINE DETECT-AND-QUARANTINE PIPELINE (demo) -> pipeline_demo.py
    green box         = explanation + audit log (PolicyEngine.explain / audit)

Example:
    python src/make_architecture.py [--out results/figures/fig1_architecture.png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import common as C

plt = C.set_plot_style()
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

BLUE = {"face": "#dbe9fb", "edge": "#2a78d6"}
ORANGE = {"face": "#fde6da", "edge": "#eb6834"}
GREEN = {"face": "#d9f3e8", "edge": "#1baf7a"}
INK = "#1a1a1a"


def box(ax, x0, y0, w, h, title, body, style, edge=None, title_size=10, body_size=9):
    """Draw a rounded box with a bold title line and a body; return its geometry."""
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                facecolor=style["face"], edgecolor=edge or style["edge"],
                                linewidth=2.0 if edge else 1.5, zorder=2))
    if body:
        ax.text(x0 + w / 2, y0 + h - 1.1, title, ha="center", va="top", fontsize=title_size,
                fontweight="bold", color=INK, zorder=3)
        ax.text(x0 + w / 2, y0 + (h - 3.0) / 2, body, ha="center", va="center",
                fontsize=body_size, color=INK, linespacing=1.35, zorder=3)
    else:
        ax.text(x0 + w / 2, y0 + h / 2, title, ha="center", va="center", fontsize=title_size,
                fontweight="bold", color=INK, zorder=3)
    return {"l": x0, "r": x0 + w, "b": y0, "t": y0 + h, "cx": x0 + w / 2, "cy": y0 + h / 2}


def arrow(ax, p, q, style="-|>", ls="-", color="#333333", lw=1.6, rad=0.0):
    """Arrow from point p to point q (edge to edge, never through a box)."""
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=16, linestyle=ls,
                                 color=color, linewidth=lw, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}", zorder=4))


def deployed_model(results: Path) -> str:
    """Scorer text from summary.json (selected model + its validated thresholds), so the
    figure always matches the actual run; generic text if evaluate.py has not run yet."""
    try:
        s = C.read_json(results / "summary.json")
        m = s["best_model"]
        t = s["thresholds"][m]
        return (f"{C.MODEL_LABELS.get(m, m)}\n(best on validation)\n"
                f"T_block = {t['block']:.3f}\nT_review = {t['review']:.3f}")
    except (OSError, KeyError, ValueError):
        return "best model\n(from summary.json)"


def draw(out: Path, results: Path = Path("results")):
    # Figure 1: system workflow diagram (matches the code exactly)
    """Draw and save Figure 1."""
    scorer_body = deployed_model(results)
    fig, ax = plt.subplots(figsize=(18, 11.0))
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 61.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------------- top row: OFFLINE TRAINING & EVALUATION (blue) -----------------
    ax.text(1, 57.5, "OFFLINE TRAINING & EVALUATION", fontsize=12, fontweight="bold",
            color=BLUE["edge"], va="center")
    ty, th, tw, gap = 40.5, 14.5, 17.0, 3.5
    xs = [1 + i * (tw + gap) for i in range(5)]
    top = [
        box(ax, xs[0], ty, tw, th, "Data",
            "EMBER-2018 v2 features (2,381-d)\n800k train (600k labelled)\n+ 200k later test;\n"
            "vectorised once in ember-env\n+ optional BODMAS", BLUE),
        box(ax, xs[1], ty, tw, th, "Pre-processing",
            "balanced subsample,\n80/20 fit/val split,\nNaN/inf → 0;\nscaling + clip (LR, MLP)",
            BLUE),
        box(ax, xs[2], ty, tw, th, "Model zoo",
            "LR | RF | XGBoost |\nLightGBM | MLP", BLUE),
        box(ax, xs[3], ty, tw, th, "Evaluation",
            "ROC / PR / TPR@FPR;\nT_block = 1% FPR,\nT_review = 5% FPR (validation);\n"
            "best model = highest val TPR@1%;\ndrift gap; transfer", BLUE),
        box(ax, xs[4], ty, tw, th, "Analysis",
            "SHAP + importance agreement,\ngroup ablation,\nnoise probe", BLUE),
    ]
    for a, b in zip(top, top[1:]):
        arrow(ax, (a["r"], a["cy"]), (b["l"], b["cy"]))

    # ------------- bottom row: ONLINE DETECT-AND-QUARANTINE PIPELINE (orange) -------------
    ax.text(1, 35.0, "ONLINE DETECT-AND-QUARANTINE PIPELINE (demo)", fontsize=12,
            fontweight="bold", color=ORANGE["edge"], va="center")
    by, bh = 17.0, 13.0
    inp = box(ax, 1, by, 14, bh, "Input",
              "scan: PE file →\nread bytes + SHA-256\n\nreplay: stored\ntest vector", ORANGE)
    fe = box(ax, 20, by, 19, bh, "Feature extraction",
             "(scan mode only)\nEMBER PEFeatureExtractor v2;\nnon-PE / invalid PE skipped;\n"
             "static parsing, never executed", ORANGE)
    sc = box(ax, 44, by, 13, bh, "ML scorer", scorer_body, ORANGE)
    pol = box(ax, 62, by, 17, bh, "Policy engine",
              "≥ T_block → BLOCK\nT_review–T_block → REVIEW\n"
              "else → ALLOW", ORANGE)
    arrow(ax, (inp["r"], inp["cy"]), (fe["l"], fe["cy"]))
    arrow(ax, (fe["r"], fe["cy"]), (sc["l"], sc["cy"]))
    arrow(ax, (sc["r"], sc["cy"]), (pol["l"], pol["cy"]))

    # three outcome boxes, fanned out from the policy engine
    ox, ow, oh = 82.5, 18, 7.0
    outs = [
        box(ax, ox, 31.0, ow, oh, "BLOCK → quarantine",
            "read-only <sha256>.bin + manifest\n(scan mode; replay: logged only)", ORANGE,
            edge="#c0392b", body_size=8.5),
        box(ax, ox, 20.0, ow, oh, "REVIEW → analyst queue",
            "review_queue.jsonl\n(nothing executed)", ORANGE, edge="#c98500", body_size=8.5),
        box(ax, ox, 10.0, ow, oh, "ALLOW → pass through", None, ORANGE, edge="#008300"),
    ]
    for o in outs:
        arrow(ax, (pol["r"], pol["cy"]), (o["l"], o["cy"]))

    # explanation + audit log (green), fed by the policy engine
    ex = box(ax, 56.5, 1.0, 24.5, 9.5, "Explanation + audit log",
             "top-3 TreeSHAP features/groups (BLOCK/REVIEW);\nscore, action, model,\n"
             "file + SHA-256 or sample index,\nUTC timestamp → audit_log.jsonl",
             GREEN)
    arrow(ax, (pol["cx"], pol["b"]), (pol["cx"], ex["t"]))

    # environment boundary: feature extraction runs in the separate ember-env
    ax.add_patch(FancyBboxPatch((fe["l"] - 2.0, fe["b"] - 1.0), fe["r"] - fe["l"] + 4.0,
                                fe["t"] - fe["b"] + 3.4, boxstyle="round,pad=0,rounding_size=1.2",
                                facecolor="none", edgecolor="#7a5195", linestyle=(0, (4, 3)),
                                linewidth=1.4, zorder=1))
    ax.text(fe["cx"], fe["t"] + 1.2, "ember-env subprocess (Python 3.10, LIEF 0.12.3)",
            ha="center", va="center", fontsize=8.5, color="#7a5195", fontstyle="italic", zorder=5)
    ax.text(1, 2.6, "Dashed purple outline = runs in the separate ember-env (ember needs\n"
            "scikit-learn < 1.2); everything else runs in the main .venv.",
            fontsize=8.5, color="#555555", va="center", linespacing=1.4)

    # curved bypass: replay mode skips feature extraction (Input -> ML scorer)
    arrow(ax, (inp["cx"], inp["b"]), (sc["cx"], sc["b"]), rad=0.32, color=ORANGE["edge"])
    # label sits on the arc's lowest point (quadratic Bezier midpoint of arc3, rad=0.32)
    ax.text((inp["cx"] + sc["cx"]) / 2, inp["b"] - 0.32 * (sc["cx"] - inp["cx"]) / 2, "replay mode", ha="center", va="center",
            fontsize=10, fontstyle="italic", color=ORANGE["edge"], zorder=5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="none"))

    # dashed hand-over: Evaluation -> ML scorer (ends pointing DOWN onto the scorer)
    ev = top[3]
    x_ev, y_mid = ev["cx"] - 4, 34.0
    ax.plot([x_ev, x_ev, sc["cx"]], [ev["b"], y_mid, y_mid], ls="--", color="#333333",
            lw=1.6, zorder=4)
    arrow(ax, (sc["cx"], y_mid), (sc["cx"], sc["t"]), ls="--")
    ax.text((x_ev + sc["cx"]) / 2, y_mid + 0.6, "best model + T_block / T_review",
            ha="center", va="bottom", fontsize=9.5, color=INK, zorder=5,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none"))

    ax.text(50.5, 60.5, "System workflow: offline training & evaluation feeds the online "
            "detect-and-quarantine pipeline", ha="center", va="center", fontsize=13,
            fontweight="bold", color=INK)
    C.save_figure(fig, out)


def main(argv=None):
    p = argparse.ArgumentParser(description="Draw Figure 1 (system workflow).")
    p.add_argument("--out", default="results/figures/fig1_architecture.png")
    p.add_argument("--results", default="results",
                   help="read best_model and its thresholds from summary.json here")
    args = p.parse_args(argv)
    draw(Path(args.out), Path(args.results))


if __name__ == "__main__":
    main()
