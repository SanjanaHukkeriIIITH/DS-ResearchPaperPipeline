"""
Reference row for Phase 1: SciBERT fine-tuned end to end on the citation
sentence alone (no graph), SciCite official splits. The published result for
this setup is about 85 macro-F1 (Beltagy et al. 2019); reproducing it here
shows our evaluation matches the standard one, and puts the frozen-feature
graph models in context.

Epoch chosen by dev macro-F1; test scored once with that epoch.

    python phase1/finetune_scibert.py --seeds 0 1 2      (from semantic_hpfrac/)
Appends to data/phase1/results/runs.csv and sections.csv (variant "scibert_finetuned").
"""

import argparse
import copy
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from build_graph import INTENTS, norm_section

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "data", "phase1", "results")
SCIBERT = "allenai/scibert_scivocab_uncased"
INTENT_NAMES = ["background", "method", "result"]


def load_split(split):
    rows = [json.loads(line) for line in open(os.path.join(ROOT, "scicite_raw_data", "scicite", f"{split}.jsonl"))]
    return ([r["string"] for r in rows], np.array([INTENTS[r["label"]] for r in rows]),
            np.array([norm_section(r.get("sectionName")) for r in rows]))


def predict(model, tok, texts, device, batch_size=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            b = tok(texts[i:i + batch_size], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            out.append(model(**b).logits.argmax(-1).cpu())
    return torch.cat(out).numpy()


def run(seed, data, args, device):
    torch.manual_seed(seed); np.random.seed(seed)
    tok = AutoTokenizer.from_pretrained(SCIBERT)
    model = AutoModelForSequenceClassification.from_pretrained(SCIBERT, num_labels=3).to(device)
    (xtr, ytr, _), (xdev, ydev, _), (xte, yte, sec) = data["train"], data["dev"], data["test"]
    steps = args.epochs * ((len(xtr) + args.batch_size - 1) // args.batch_size)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    best = (-1.0, 0, None)
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.permutation(len(xtr))
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            b = tok([xtr[j] for j in idx], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            loss = F.cross_entropy(model(**b).logits, torch.tensor(ytr[idx], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
        dev_f1 = f1_score(ydev, predict(model, tok, xdev, device), average="macro")
        print(f"  seed {seed} epoch {epoch}: dev macro-F1 {dev_f1:.4f}", flush=True)
        if dev_f1 > best[0]:
            best = (dev_f1, epoch, copy.deepcopy({k: v.cpu() for k, v in model.state_dict().items()}))
    model.load_state_dict(best[2])
    if args.save:
        out = os.path.join(RESULTS, "scibert_finetuned")
        model.save_pretrained(out); tok.save_pretrained(out)
        print(f"  saved model -> {out}", flush=True)
    pred = predict(model, tok, xte, device)
    per_class = f1_score(yte, pred, average=None, labels=[0, 1, 2])
    row = dict(variant="scibert_finetuned", seed=seed, dev_macro_f1=best[0],
               test_macro_f1=f1_score(yte, pred, average="macro"), test_accuracy=float((pred == yte).mean()),
               best_epoch=best[1], epochs_run=args.epochs, lam=float("nan"),
               **{f"test_f1_{n}": f for n, f in zip(INTENT_NAMES, per_class)})
    sections = [dict(variant="scibert_finetuned", seed=seed, section=s, n=int((sec == s).sum()),
                     test_macro_f1=f1_score(yte[sec == s], pred[sec == s], average="macro"),
                     test_accuracy=float((yte[sec == s] == pred[sec == s]).mean()),
                     **{f"n_{c}": int((yte[sec == s] == i).sum()) for i, c in enumerate(INTENT_NAMES)})
                for s in sorted(set(sec))]
    return row, sections


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--save", action="store_true",
                    help="save the dev-best model (used to label crawled edges in Phase 3/4)")
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    device = torch.device(args.device)
    data = {s: load_split(s) for s in ("train", "dev", "test")}
    for seed in args.seeds:
        t0 = time.time()
        row, sections = run(seed, data, args, device)
        print(f"scibert_finetuned seed {seed}: dev {row['dev_macro_f1']:.4f} test {row['test_macro_f1']:.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        if args.save:
            continue   # the saved model's scores are already in runs.csv from the original runs
        for name, rows in (("runs", [row]), ("sections", sections)):
            path = os.path.join(RESULTS, f"{name}.csv")
            pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


if __name__ == "__main__":
    main()
