"""
Phase 1 training and evaluation on SciCite's official splits.

For each variant and seed: train on the train split, keep the epoch with the
best dev macro-F1 (early stopping), then score the test split once with that
checkpoint. Test labels are never used for training or model selection.

    python phase1/train.py --variants all --seeds 0 1 2 3 4      (from semantic_hpfrac/)
    python phase1/train.py --export full                          (predictions for the metric)

Outputs in data/phase1/results/:
    runs.csv       one row per (variant, seed): dev/test macro-F1, per-class F1, lambda, epochs
    sections.csv   test macro-F1 per citation section, per (variant, seed)
    best_<variant>.pt  checkpoint of the seed with the best DEV F1
    edge_predictions_phase1.parquet  (with --export) intents + attention for every edge
"""

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

from model import CITES, IntentModel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "data", "phase1")
RESULTS = os.path.join(P1, "results")
INTENT_NAMES = ["background", "method", "result"]

VARIANTS = {
    "mlp":          dict(conv="none", use_authors=False, hop2=True),
    "gat":          dict(conv="gat", use_authors=False, hop2=True),
    "temporal_gat": dict(conv="temporal_gat", use_authors=False, hop2=True),
    "full":         dict(conv="temporal_gat", use_authors=True, hop2=True),
    "full_no_hop2": dict(conv="temporal_gat", use_authors=True, hop2=False),
}


def load(hop2, device):
    data = torch.load(os.path.join(P1, "graph.pt"), weights_only=False)
    edges = pd.read_parquet(os.path.join(P1, "edges.parquet"))
    if not hop2:
        keep = (data[CITES].hop == 1)
        e = data[CITES]
        for k in ("edge_index", "edge_attr", "delta_t", "y", "split", "hop"):
            v = e[k]
            e[k] = v[:, keep] if k == "edge_index" else v[keep]
        edges = edges[keep.numpy()].reset_index(drop=True)
    return data.to(device), edges


def evaluate(model, data, ids):
    model.eval()
    with torch.no_grad():
        pred = model(data, ids).argmax(-1).cpu().numpy()
    y = data[CITES].y[ids].cpu().numpy()
    return pred, y, f1_score(y, pred, average="macro")


def run(variant, seed, data, edges, args):
    cfg = VARIANTS[variant]
    torch.manual_seed(seed); np.random.seed(seed)
    split = data[CITES].split
    train_ids, dev_ids, test_ids = (torch.where(split == s)[0] for s in (0, 1, 2))
    y = data[CITES].y

    model = IntentModel(conv=cfg["conv"], use_authors=cfg["use_authors"], hidden=args.hidden,
                        dropout=args.dropout).to(data[CITES].edge_attr.device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best = (-1.0, 0, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        loss = F.cross_entropy(model(data, train_ids), y[train_ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        _, _, dev_f1 = evaluate(model, data, dev_ids)
        if dev_f1 > best[0]:
            best = (dev_f1, epoch, copy.deepcopy(model.state_dict()))
        if epoch - best[1] >= args.patience:
            break
    model.load_state_dict(best[2])

    pred, gold, test_f1 = evaluate(model, data, test_ids)
    per_class = f1_score(gold, pred, average=None, labels=[0, 1, 2])
    row = dict(variant=variant, seed=seed, dev_macro_f1=best[0], test_macro_f1=test_f1,
               test_accuracy=float((pred == gold).mean()), best_epoch=best[1], epochs_run=epoch,
               lam=model.lam, **{f"test_f1_{n}": f for n, f in zip(INTENT_NAMES, per_class)})

    sec = edges.loc[test_ids.cpu().numpy(), "section"].to_numpy()
    sections = [dict(variant=variant, seed=seed, section=s, n=int((sec == s).sum()),
                     test_macro_f1=f1_score(gold[sec == s], pred[sec == s], average="macro"),
                     test_accuracy=float((gold[sec == s] == pred[sec == s]).mean()),
                     **{f"n_{c}": int((gold[sec == s] == i).sum()) for i, c in enumerate(INTENT_NAMES)})
                for s in sorted(set(sec))]
    return row, sections, model


def export(variant, data, edges, device):
    """Intent probabilities and attention for every citation edge, in the column
    layout Phase 2/5 read (citing_paper_id, cited_paper_id, predicted_intent, raw_importance)."""
    cfg = VARIANTS[variant]
    ckpt = torch.load(os.path.join(RESULTS, f"best_{variant}.pt"), weights_only=False)
    model = IntentModel(conv=cfg["conv"], use_authors=cfg["use_authors"], **ckpt["hparams"]).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()
    n = data[CITES].edge_index.size(1)
    with torch.no_grad():
        probs = torch.cat([F.softmax(model(data, ids), -1).cpu()
                           for ids in torch.arange(n, device=device).split(50_000)])
        alpha, alpha_content = model.attention()
    out = edges[["citing_id", "cited_id", "hop", "split", "label", "section", "delta_t", "delta_t_missing", "has_context"]].copy()
    out = out.rename(columns={"citing_id": "citing_paper_id", "cited_id": "cited_paper_id", "label": "gold_intent"})
    out["predicted_intent"] = [INTENT_NAMES[i] for i in probs.argmax(-1).tolist()]
    for i, name in enumerate(INTENT_NAMES):
        out[f"p_{name}"] = probs[:, i].numpy()
    # raw_importance: attention with the decay term removed, normalised over each
    # cited paper's citers. core.metrics applies decay itself, so this avoids
    # counting it twice. alpha_with_decay is what the model actually used.
    out["raw_importance"] = alpha_content.cpu().numpy()
    out["alpha_with_decay"] = alpha.cpu().numpy()
    out["learned_lambda"] = model.lam
    # Hop-2 edges without a citation sentence are classified from the
    # placeholder text and come out ~99% Background; flag them so the metric
    # can treat their intent as unknown.
    path = os.path.join(RESULTS, "edge_predictions_phase1.parquet")
    out.to_parquet(path, index=False)
    print(f"saved {len(out):,} edges -> {path}  (lambda = {model.lam:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["all"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--export", metavar="VARIANT", help="only export predictions from best_<VARIANT>.pt")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    device = torch.device(args.device)

    if args.export:
        data, edges = load(VARIANTS[args.export]["hop2"], device)
        return export(args.export, data, edges, device)

    variants = list(VARIANTS) if args.variants == ["all"] else args.variants
    for variant in variants:
        data, edges = load(VARIANTS[variant]["hop2"], device)
        best_dev = -1.0
        for seed in args.seeds:
            t0 = time.time()
            row, sections, model = run(variant, seed, data, edges, args)
            print(f"{variant:13s} seed {seed}: dev {row['dev_macro_f1']:.4f} test {row['test_macro_f1']:.4f} "
                  f"lambda {row['lam']:.4f} epoch {row['best_epoch']} ({time.time() - t0:.0f}s)", flush=True)
            for name, rows in (("runs", [row]), ("sections", sections)):
                path = os.path.join(RESULTS, f"{name}.csv")
                pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            if row["dev_macro_f1"] > best_dev:
                best_dev = row["dev_macro_f1"]
                torch.save({"state": model.state_dict(), "seed": seed,
                            "hparams": dict(hidden=args.hidden, dropout=args.dropout)},
                           os.path.join(RESULTS, f"best_{variant}.pt"))


if __name__ == "__main__":
    main()
