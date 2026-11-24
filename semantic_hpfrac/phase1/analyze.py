"""
Extra Phase 1 analysis for the report (PHASE1_REPORT.md).

    python phase1/analyze.py        (from semantic_hpfrac/; needs graph.pt, best_*.pt, runs.csv,
                                     edge_predictions_phase1.parquet)

Writes data/phase1/results/analysis/*.csv and prints everything:
  1. seed-level Welch t-tests: each variant vs the no-graph MLP
  2. paired bootstrap (test set) of macro-F1 difference, best-dev checkpoint of each variant vs MLP
  3. confusion matrices on test (best checkpoints)
  4. test macro-F1 by how much Hop-2 context the citing paper has
  5. what the exported attention encodes (Hop-2 edges)
  6. time gaps and the learned decay
"""

import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CITES, IntentModel  # noqa: E402
from train import INTENT_NAMES, P1, RESULTS, VARIANTS, load  # noqa: E402

OUT = os.path.join(RESULTS, "analysis")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def test_predictions(variant):
    data, edges = load(VARIANTS[variant]["hop2"], DEVICE)
    ckpt = torch.load(os.path.join(RESULTS, f"best_{variant}.pt"), weights_only=False)
    model = IntentModel(conv=VARIANTS[variant]["conv"], use_authors=VARIANTS[variant]["use_authors"],
                        **ckpt["hparams"]).to(DEVICE)
    model.load_state_dict(ckpt["state"])
    model.eval()
    ids = torch.where(data[CITES].split == 2)[0]
    with torch.no_grad():
        pred = model(data, ids).argmax(-1).cpu().numpy()
    e = edges.loc[ids.cpu().numpy(), ["citing_id", "cited_id"]].reset_index(drop=True)
    return pred, data[CITES].y[ids].cpu().numpy(), e


def main():
    os.makedirs(OUT, exist_ok=True)
    runs = pd.read_csv(os.path.join(RESULTS, "runs.csv")).drop_duplicates(["variant", "seed"], keep="last")

    # 1. seed-level tests
    print("== 1. Test macro-F1 vs MLP across seeds (Welch t-test) ==")
    base = runs.loc[runs.variant == "mlp", "test_macro_f1"]
    rows = []
    for v in ["scibert_finetuned", "gat", "temporal_gat", "full", "full_no_hop2"]:
        x = runs.loc[runs.variant == v, "test_macro_f1"]
        t, p = stats.ttest_ind(x, base, equal_var=False)
        rows.append(dict(variant=v, diff_vs_mlp=100 * (x.mean() - base.mean()), t=t, p=p))
    seed_tests = pd.DataFrame(rows).round(4)
    print(seed_tests.to_string(index=False))

    # 2-4. best checkpoints on test
    preds = {}
    for v in VARIANTS:
        preds[v], gold, test_edges = test_predictions(v)
    rng = np.random.default_rng(0)
    n = len(gold)
    boot = rng.integers(0, n, size=(1000, n))
    print("\n== 2. Paired bootstrap on test, best-dev checkpoints (macro-F1 diff vs MLP, 1,000 draws) ==")
    rows = []
    for v in VARIANTS:
        if v == "mlp":
            continue
        d = np.array([f1_score(gold[b], preds[v][b], average="macro") -
                      f1_score(gold[b], preds["mlp"][b], average="macro") for b in boot])
        point = f1_score(gold, preds[v], average="macro") - f1_score(gold, preds["mlp"], average="macro")
        rows.append(dict(variant=v, diff=100 * point, ci_low=100 * np.percentile(d, 2.5),
                         ci_high=100 * np.percentile(d, 97.5), share_below_0=(d < 0).mean()))
    paired = pd.DataFrame(rows).round(3)
    print(paired.to_string(index=False))

    print("\n== 3. Confusion matrices on test (rows gold, cols predicted: B, M, R) ==")
    cms = []
    for v in ["mlp", "full"]:
        cm = confusion_matrix(gold, preds[v], labels=[0, 1, 2])
        print(v); print(pd.DataFrame(cm, index=INTENT_NAMES, columns=INTENT_NAMES))
        for i, g in enumerate(INTENT_NAMES):
            cms.append(dict(variant=v, gold=g, **{f"pred_{p}": int(cm[i, j]) for j, p in enumerate(INTENT_NAMES)}))

    print("\n== 4. Test macro-F1 by Hop-2 context of the citing paper ==")
    edges = pd.read_parquet(os.path.join(P1, "edges.parquet"))
    h2 = edges[edges.hop == 2]
    ctx = h2[h2.has_context].groupby("cited_id").size()
    k = test_edges["citing_id"].map(ctx).fillna(0).to_numpy()
    bins = pd.cut(k, [-1, 0, 9, 10_000], labels=["0", "1-9", "10+"])
    rows = []
    for b in bins.categories:
        m = np.asarray(bins == b)
        rows.append(dict(hop2_citers_with_context=b, n=int(m.sum()),
                         **{v: 100 * f1_score(gold[m], preds[v][m], average="macro") for v in VARIANTS}))
    by_ctx = pd.DataFrame(rows).round(1)
    print(by_ctx.to_string(index=False))

    print("\n== 5. Exported attention on Hop-2 edges ==")
    pr = pd.read_parquet(os.path.join(RESULTS, "edge_predictions_phase1.parquet"))
    pr = pr[pr.hop == 2].copy()
    deg = pr.groupby("cited_paper_id")["citing_paper_id"].transform("size")
    pr["att_x_deg"] = pr["raw_importance"] * deg  # 1.0 = uniform share of the cited paper's citers
    pr["att_decay_x_deg"] = pr["alpha_with_decay"] * deg
    att = pr[deg > 1].groupby(["has_context", "predicted_intent"])["att_x_deg"].agg(["size", "mean", "std"]).round(3)
    print("attention x in-degree (1 = uniform), cited papers with 2+ citers:"); print(att)
    multi = pr[deg > 1]
    rho_c, _ = stats.spearmanr(multi["att_x_deg"], multi["delta_t"])
    rho_d, _ = stats.spearmanr(multi["att_decay_x_deg"], multi["delta_t"])
    ent = multi.groupby("cited_paper_id")["raw_importance"].apply(lambda a: -(a * np.log(a + 1e-12)).sum() / np.log(len(a)))
    print(f"Spearman(attention, delta_t): content-only {rho_c:.3f}, with decay {rho_d:.3f}")
    print(f"normalised entropy of content attention per cited paper: median {ent.median():.3f} "
          f"(1 = uniform), 10th pct {ent.quantile(.1):.3f}")

    print("\n== 6. Time gaps and decay ==")
    allp = pd.read_parquet(os.path.join(RESULTS, "edge_predictions_phase1.parquet"))
    gaps = allp[~allp.delta_t_missing].groupby("hop")["delta_t"].describe(percentiles=[.25, .5, .75, .9]).round(1)
    print(gaps)
    lam = runs[runs.variant.isin(["temporal_gat", "full", "full_no_hop2"])].groupby("variant")["lam"].agg(["mean", "std"])
    lam["half_life_years"] = np.log(2) / lam["mean"]
    print(lam.round(3))

    for name, df in [("seed_tests", seed_tests), ("paired_bootstrap", paired), ("confusion", pd.DataFrame(cms)),
                     ("by_hop2_context", by_ctx), ("attention_by_intent", att.reset_index()),
                     ("time_gaps", gaps.reset_index()), ("lambda", lam.round(4).reset_index())]:
        df.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    print(f"\nsaved to {OUT}")


if __name__ == "__main__":
    main()
