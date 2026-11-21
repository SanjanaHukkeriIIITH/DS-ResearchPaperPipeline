"""
Phase 2 figure (two panels), from the outputs of derive_intent_weights.py.

  (a) Key-citation rate by intent and mention count: the confounder.
      Background pairs are mentioned more often, and the flag rises with mentions.
  (b) Derived intent weights with 95% CIs, by estimate, against the hand-set values.

Run after derive_intent_weights.py:
    python3 phase2_exps/plot_phase2.py
Output: phase2_exps/reports/phase2_weights_figure.{png,pdf}
"""

import os

import numpy as np
import pandas as pd

from derive_intent_weights import HAND_SET, REPORTS, load_pairs

COLORS = {"background": "#8a8a8a", "method": "#2a78d6", "result": "#eb6834"}
MARKERS = {"background": "o", "method": "s", "result": "D"}
ESTIMATES = [  # (csv name, label), top to bottom
    ("main_MH_stratified", "Main: MH, stratified"),
    ("main_MH_train_only", "  train split"),
    ("main_MH_dev_only", "  dev split"),
    ("main_MH_test_only", "  test split"),
    ("single_mention", "Single-mention pairs"),
    ("logit_or", "Logistic odds ratio"),
    ("raw_pairs", "Raw pairs (confounded)"),
    ("info_content", "Information content"),
]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    _, pairs = load_pairs()
    single = pairs[pairs["intent"] != "mixed"].assign(m=lambda d: d["n_mentions"].clip(upper=3))
    weights = pd.read_csv(os.path.join(REPORTS, "phase2_intent_weights.csv"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200,
                                   gridspec_kw={"width_ratios": [1, 1.35]})

    # (a) confounder
    offsets = {"background": -0.12, "method": 0.0, "result": 0.12}
    for intent in ["background", "method", "result"]:
        g = single[single["intent"] == intent].groupby("m")["key"].agg(["sum", "size"])
        g = g[g["size"] >= 20]  # too few pairs to show a rate
        lo, hi = wilson(g["sum"], g["size"])
        rate = g["sum"] / g["size"]
        x = g.index + offsets[intent]
        ax1.errorbar(x, rate, yerr=[rate - lo, hi - rate], fmt=MARKERS[intent] + "-", color=COLORS[intent],
                     markersize=6, linewidth=2, capsize=3, label=intent.capitalize())
    ax1.set_xticks([1, 2, 3], ["1", "2", "3+"])
    ax1.set_xlabel("mentions of the cited paper (per pair)")
    ax1.set_ylabel("share flagged influential by S2")
    ax1.set_ylim(0, 1)
    ax1.set_title("(a) The flag rises with mentions", fontsize=10)
    ax1.legend(frameon=False, fontsize=8, loc="upper left")

    # (b) forest plot
    y = np.arange(len(ESTIMATES))[::-1]
    for intent, dy in (("method", 0.13), ("result", -0.13)):
        w = weights[weights["intent"] == intent].set_index("estimate")
        for yi, (name, _) in zip(y, ESTIMATES):
            r = w.loc[name]
            ax2.errorbar(r["weight"], yi + dy, xerr=[[r["weight"] - r["ci_low"]], [r["ci_high"] - r["weight"]]],
                         fmt=MARKERS[intent], color=COLORS[intent], markersize=5, linewidth=1.6, capsize=2.5,
                         label=intent.capitalize() if yi == y[0] else None)
        ax2.axvline(HAND_SET[intent], color=COLORS[intent], linestyle=":", linewidth=1.4,
                    label=f"hand-set {intent} ({HAND_SET[intent]})")
    ax2.axvline(1.0, color="#8a8a8a", linewidth=1.2, label="Background = 1")
    ax2.axhspan(y[0] - 0.45, y[0] + 0.45, color="#f0f0f0", zorder=0)
    ax2.set_yticks(y, [lbl for _, lbl in ESTIMATES], fontsize=8)
    ax2.set_xlabel("weight relative to Background (95% CI)")
    ax2.set_title("(b) Derived intent weights", fontsize=10)
    ax2.legend(frameon=False, fontsize=7, loc="lower right")

    for ax in (ax1, ax2):
        ax.grid(True, axis="x" if ax is ax2 else "y", color="#e3e3e3", linewidth=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(REPORTS, f"phase2_weights_figure.{ext}"))
    print(f"Saved phase2_weights_figure.png/.pdf in {REPORTS}")


if __name__ == "__main__":
    main()
