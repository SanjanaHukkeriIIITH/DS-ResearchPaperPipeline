"""
Phase 2: derive the intent weights from data (see PHASE2_PLAN.md).

Question: when a paper cites another with a given intent, how often is that
citation one that Semantic Scholar's influential-citation classifier flags
(SciCite field `isKeyCitation`)? Background = 1.0 is the reference, as in the
metric, so weight(k) = P(key | k) / P(key | background).

Data: SciCite gold labels, train/dev/test (one row per citation MENTION),
collapsed to one row per (citing, cited) paper pair.

MAIN estimate (fixed before computing it):
  Mantel-Haenszel risk ratio of `isKeyCitation`, intent k vs Background,
  stratified by split x mention count.
  - Why stratify by mention count: S2's flag rises steeply with how often the
    cited paper is mentioned, and Background pairs are mentioned more often.
    Comparing intents at the same mention count removes that confounder.
  - Why only 1-2 mentions: Method/Result pairs almost never have 3+ mentions,
    so there is nothing to compare Background against there (any model that
    "controls" for it is extrapolating).
  - Why only single-label pairs: a pair whose mentions carry different intents
    has no single intent; assigning one by a priority rule biases the result.
  - Why also stratify by split: the SciCite splits have different key rates.
  CI: 95% percentile bootstrap, resampling paper pairs (citing papers almost
  never appear in two pairs, so this equals a citing-paper cluster bootstrap).

Contrasts (reported, not used as the default):
  raw_pairs          rate ratio on all deduped pairs, no control (mixed-label
                     pairs counted under each label they carry, weighted equally)
  single_mention     rate ratio on pairs with exactly one mention
  logit_or           odds ratio from logit(key ~ intent + log mentions + split)
  info_content       -log P(intent) / -log P(background)  (rarity, not influence)
  per-split MH       the main estimate within each split separately

Outputs (phase2_exps/reports/):
  phase2_intent_weights.csv   one row per estimate x intent, with 95% CI
  phase2_policies.csv         weight sets to pass to the Phase 5 sensitivity grid
  phase2_mention_strata.csv   key rate by intent x mention count (the confounder)

Run:  python3 phase2_exps/derive_intent_weights.py [--n-boot 1000] [--seed 0]
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SCICITE = os.path.join(os.path.dirname(HERE), "scicite_raw_data", "scicite")
REPORTS = os.path.join(HERE, "reports")
INTENTS = ["background", "method", "result"]
SPLITS = ["train", "dev", "test"]
MAX_MENTIONS = 2
HAND_SET = {"background": 1.0, "method": 1.5, "result": 1.2}


def load_pairs():
    rows = []
    for split in SPLITS:
        with open(os.path.join(SCICITE, f"{split}.jsonl"), encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                rows.append((split, d["citingPaperId"], d["citedPaperId"],
                             str(d["label"]).lower().strip(), bool(d["isKeyCitation"])))
    m = pd.DataFrame(rows, columns=["split", "citing", "cited", "intent", "key"])
    m = m[m["intent"].isin(INTENTS)]
    g = m.groupby(["citing", "cited"])
    pairs = g.agg(split=("split", "first"), n_mentions=("intent", "size"),
                  n_labels=("intent", "nunique"), intent=("intent", "first"),
                  key=("key", "max")).reset_index()
    labels = g["intent"].agg(lambda s: sorted(set(s))).rename("labels").reset_index()
    pairs = pairs.merge(labels, on=["citing", "cited"])
    pairs.loc[pairs["n_labels"] > 1, "intent"] = "mixed"
    return m, pairs


def mh_ratio(df, k):
    """Mantel-Haenszel risk ratio P(key|k)/P(key|background) over split x mention strata."""
    num = den = 0.0
    for _, s in df[df["intent"].isin([k, "background"])].groupby(["split", "n_mentions"]):
        a = s[s["intent"] == k]
        b = s[s["intent"] == "background"]
        if len(a) == 0 or len(b) == 0:
            continue
        n = len(a) + len(b)
        num += a["key"].sum() * len(b) / n
        den += b["key"].sum() * len(a) / n
    return num / den if den > 0 else np.nan


def rate_ratio(df, k):
    r = df.groupby("intent")["key"].mean()
    return r.get(k, np.nan) / r["background"]


def raw_pairs_ratio(pairs, k):
    # every pair counts once under each label it carries
    ex = pairs.explode("labels")
    r = ex.groupby("labels")["key"].mean()
    return r.get(k, np.nan) / r["background"]


def logit_or(df, k):
    import statsmodels.formula.api as smf
    d = df.assign(key=df["key"].astype(int), log_m=np.log(df["n_mentions"]))
    fit = smf.logit('key ~ C(intent, Treatment("background")) + log_m + C(split)', d).fit(disp=0)
    name = f'C(intent, Treatment("background"))[T.{k}]'
    return float(np.exp(fit.params[name])) if name in fit.params else np.nan


def info_content(df, k):
    p = df["intent"].value_counts(normalize=True)
    return np.log(p[k]) / np.log(p["background"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    mentions, pairs = load_pairs()
    single = pairs[pairs["intent"] != "mixed"]
    main_set = single[single["n_mentions"] <= MAX_MENTIONS]
    print(f"SciCite: {len(mentions):,} mentions -> {len(pairs):,} paper pairs "
          f"({(pairs['intent'] == 'mixed').sum()} with mixed intents)")
    print(f"Main estimate uses {len(main_set):,} single-label pairs with <= {MAX_MENTIONS} mentions "
          f"({len(main_set) / len(single):.1%} of single-label pairs)\n")

    # The confounder, shown directly
    strata = (single.assign(m=single["n_mentions"].clip(upper=5))
              .groupby(["m", "intent"])["key"].agg(pairs="size", key_rate="mean").reset_index()
              .rename(columns={"m": "mentions (5 = 5+)"}))
    print("Key-citation rate by intent and mention count (single-label pairs):")
    print(strata.pivot(index="mentions (5 = 5+)", columns="intent", values=["pairs", "key_rate"])
          .round(3).to_string(), "\n")

    estimates = {
        "main_MH_stratified": (main_set, mh_ratio),
        "raw_pairs": (pairs, raw_pairs_ratio),
        "single_mention": (single[single["n_mentions"] == 1], rate_ratio),
        "logit_or": (single, logit_or),
        "info_content": (single, info_content),
    }
    for split in SPLITS:
        estimates[f"main_MH_{split}_only"] = (main_set[main_set["split"] == split], mh_ratio)

    rng = np.random.default_rng(args.seed)
    rows = []
    for name, (df, fn) in estimates.items():
        point = {k: fn(df, k) for k in ("method", "result")}
        boot = {k: [] for k in point}
        n_boot = args.n_boot if name != "logit_or" else min(args.n_boot, 300)  # logit refits are slow
        for _ in range(n_boot):
            s = df.iloc[rng.integers(0, len(df), len(df))]
            for k in point:
                boot[k].append(fn(s, k))
        for k in INTENTS:
            if k == "background":
                lo = hi = w = 1.0
            else:
                w = point[k]
                lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
            rows.append({"estimate": name, "intent": k, "weight": round(float(w), 3),
                         "ci_low": round(float(lo), 3), "ci_high": round(float(hi), 3),
                         "n_pairs": len(df)})
    out = pd.DataFrame(rows)

    wide = out[out["intent"] != "background"].pivot(index="estimate", columns="intent",
                                                     values=["weight", "ci_low", "ci_high"])
    wide = wide.reindex(list(estimates))
    print("Derived weights (Background = 1.0), 95% bootstrap CI:")
    for name in estimates:
        r = wide.loc[name]
        print(f"  {name:<24} method {r[('weight', 'method')]:.2f} [{r[('ci_low', 'method')]:.2f}, "
              f"{r[('ci_high', 'method')]:.2f}]   result {r[('weight', 'result')]:.2f} "
              f"[{r[('ci_low', 'result')]:.2f}, {r[('ci_high', 'result')]:.2f}]")
    print(f"  {'hand_set (paper)':<24} method {HAND_SET['method']:.2f}   result {HAND_SET['result']:.2f}")

    m = wide.loc["main_MH_stratified"]
    def side(k):
        lo, hi = m[("ci_low", k)], m[("ci_high", k)]
        return "above" if lo > 1 else "below" if hi < 1 else "not distinguishable from"
    order = sorted(INTENTS, key=lambda k: -(1.0 if k == "background" else m[("weight", k)]))
    print(f"\nMain estimate: Method is {side('method')} Background, Result is {side('result')} Background "
          f"(95% CI). Point-estimate order: {' > '.join(order)}.")
    for k in ("method", "result"):
        inside = m[("ci_low", k)] <= HAND_SET[k] <= m[("ci_high", k)]
        print(f"Hand-set {k} weight {HAND_SET[k]} is {'inside' if inside else 'outside'} the main 95% CI.")

    policies = pd.DataFrame([
        {"policy": "derived-main (MH)", "w_method": round(m[("weight", "method")], 2),
         "w_result": round(m[("weight", "result")], 2), "w_background": 1.0},
        {"policy": "derived-info-content",
         "w_method": round(wide.loc["info_content", ("weight", "method")], 2),
         "w_result": round(wide.loc["info_content", ("weight", "result")], 2), "w_background": 1.0},
    ])
    os.makedirs(REPORTS, exist_ok=True)
    out.to_csv(os.path.join(REPORTS, "phase2_intent_weights.csv"), index=False)
    policies.to_csv(os.path.join(REPORTS, "phase2_policies.csv"), index=False)
    strata.to_csv(os.path.join(REPORTS, "phase2_mention_strata.csv"), index=False)
    print(f"\nSaved phase2_intent_weights.csv, phase2_policies.csv, phase2_mention_strata.csv in {REPORTS}")


if __name__ == "__main__":
    main()
