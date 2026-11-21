"""
Paper tables from data/phase1/results/{runs,sections}.csv.

    python phase1/summarize.py        (from semantic_hpfrac/)
Writes data/phase1/results/table_ablation.csv and table_sections.csv and prints both.
"""

import os

import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "phase1", "results")
ORDER = ["scibert_finetuned", "mlp", "gat", "temporal_gat", "full", "full_no_hop2"]
LABELS = {
    "scibert_finetuned": "SciBERT fine-tuned, sentence only (reference)",
    "mlp": "Frozen SciBERT + MLP (no graph)",
    "gat": "+ edge-aware GAT (no decay)",
    "temporal_gat": "+ temporal decay (TemporalGAT)",
    "full": "+ author edges (full HGNN)",
    "full_no_hop2": "full HGNN without Hop-2 edges",
}


def mean_std(g, col):
    return f"{100 * g[col].mean():.1f} ± {100 * g[col].std(ddof=1):.1f}" if len(g) > 1 else f"{100 * g[col].mean():.1f}"


def main():
    runs = pd.read_csv(os.path.join(RESULTS, "runs.csv"))
    runs = runs.drop_duplicates(["variant", "seed"], keep="last")
    rows = []
    for v in [v for v in ORDER if v in set(runs["variant"])]:
        g = runs[runs["variant"] == v]
        rows.append({"model": LABELS[v], "seeds": len(g), "dev macro-F1": mean_std(g, "dev_macro_f1"),
                     "test macro-F1": mean_std(g, "test_macro_f1"),
                     **{f"test F1 {c}": mean_std(g, f"test_f1_{c}") for c in ("background", "method", "result")},
                     "lambda": f"{g['lam'].mean():.3f}" if g["lam"].notna().all() and g["lam"].gt(0).any() else ""})
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS, "table_ablation.csv"), index=False)
    print(table.to_string(index=False))

    sec = pd.read_csv(os.path.join(RESULTS, "sections.csv")).drop_duplicates(["variant", "seed", "section"], keep="last")
    piv = (sec.groupby(["section", "variant"])["test_macro_f1"].mean().mul(100).round(1)
              .unstack("variant").reindex(columns=[v for v in ORDER if v in set(sec["variant"])]))
    # Macro-F1 inside one section is unstable when a class is nearly absent
    # there (e.g. few Background/Result citations in Methods), so report the
    # intent mix and accuracy alongside it.
    first = sec.groupby("section").first()
    mix = first[["n_background", "n_method", "n_result"]].div(first["n"], axis=0).mul(100).round(0)
    piv.insert(0, "n_test", first["n"])
    for c in ("background", "method", "result"):
        piv.insert(1 + ["background", "method", "result"].index(c), f"% {c}", mix[f"n_{c}"])
    acc = (sec.groupby(["section", "variant"])["test_accuracy"].mean().mul(100).round(1)
              .unstack("variant").add_prefix("acc "))
    piv = piv.join(acc)
    piv.to_csv(os.path.join(RESULTS, "table_sections.csv"))
    print("\nTest macro-F1 (and accuracy) by citation section, mean over seeds:")
    print(piv.to_string())


if __name__ == "__main__":
    main()
