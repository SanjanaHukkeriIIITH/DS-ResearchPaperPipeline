# Phase 2 report: data-derived intent weights

Status: done for now (Nov 21). Two follow-ups wait on other phases (section 10).
Branch: `phase2-weights` (built on `phase5-experiments`).
Code: `phase2_exps/derive_intent_weights.py`, `phase2_exps/plot_phase2.py`, and the `--extra-policies` option in `phase5_exps/phase5_sensitivity_analysis.py`.

---

## 1. Goal

Semantic hp-frac weights every citation by *why* it was made: Method, Result or Background. Earlier versions of the paper set these weights by hand (**Method 1.5, Result 1.2, Background 1.0**). Phase 2 replaces them with weights **measured from data that is independent of our metric and of our evaluation set**, with uncertainty intervals.

It's done when we have:
1. one main weight set, computed by a method fixed in advance, with 95% CIs;
2. contrast estimates showing how much the answer depends on the method;
3. a reproducible script and a table and figure ready for the paper;
4. the weights wired into the Phase 5 sensitivity grid, so their effect on rankings can be measured once real data exists.

**Out of scope:**
- **λ (time decay):** set by the Phase 1 retrain.
- **δ (attention baseline):** covered by the Phase 5 sweep.
- **Whether Semantic hp-frac is *better*:** that's the Phase 4 held-out test (section 10).

## 2. Why this matters

- **Hand-set numbers invite the question "why these?"** Any reviewer will ask it, and "intuition" isn't an answer.
- **The intent weights are the core of the semantic idea.** If the data says Method citations are no more influential than Background ones, weighting by intent has no basis, and we need to know that before writing the paper.
- **Choosing the weights before looking at the evaluation set** keeps the main result (Phase 4) honest. If we tuned the weights on the award-winner list, the award-winner result would mean nothing.

## 3. What the weights do in the metric

From `core/metrics.py`:

- Edge weight: w(c→p) = **intent weight** × exp(−|λ|·Δt) × attention term
- S(c) = sum of w over the Hop-2 citations into Hop-1 paper c
- Sh_p = largest h such that at least h citers c of p have S(c) ≥ h

Consequences for Phase 2:
- **The weights act on Hop-2 edges:** how Hop-2 papers cite Hop-1 papers. We need a general estimate of how much each kind of citation reflects real use, not something specific to our Hop-0 papers.
- **Background = 1.0 is the reference.** With all weights at 1 (and decay and attention off), the metric is exactly standard hp-frac. The derived weights are expressed relative to Background so this stays true.
- **Scale matters, not just ratios,** because S(c) is compared with an integer h. That's another reason to keep Background at exactly 1.

## 4. Data

**SciCite** (`scicite_raw_data/scicite/{train,dev,test}.jsonl`), the dataset our classifier is trained on.

- **One row per citation *mention*:** a sentence in paper A that cites paper B. Each row has a gold intent label (background / method / result, from human annotation) and S2's `isKeyCitation` flag for the A→B pair.
- 11,020 mentions (train 8,243 · dev 916 · test 1,861).
- Collapsed to **6,675 unique (citing, cited) paper pairs** (train 4,691 · dev 355 · test 1,629).
- **575 pairs (8.6%)** have mentions with different intent labels ("mixed").
- Citing papers almost never repeat: 6,625 citing papers for 6,675 pairs, so pairs are close to independent.

**The signal: Semantic Scholar's influential-citation flag** (`isKeyCitation`).
- It comes from Semantic Scholar's classifier, trained on human judgements of whether a citing paper actually **uses or extends** the cited work, as opposed to mentioning it in passing. (As far as we know, the reference is Valenzuela, Ha & Etzioni, 2015, "Identifying Meaningful Citations"; check the paper before citing it.)
- It was produced by neither our pipeline nor the SciCite annotators, so it isn't circular with our labels, our classifier or our Phase 4 ground truth.
- It is set per *pair*, not per mention: it's identical across all mentions of a pair in 99.3% of pairs. When mentions disagree, we take "any mention flagged".

**What we did not use, and why:**
- **The old April model's predicted intents** label 77% of Hop-2 edges Method, while SciCite's gold share is about 27%. They're badly skewed.
- **Section headers** were used by SciCite's annotators when labelling intent: 88% of Methods-section citations are labelled Method. Using them would be circular.
- **The Hop-2 in-degree of Hop-1 papers** is capped at 50 by our crawl (35% of papers hit the cap), measures the wrong edge, and comes out flat (about 28 citers for every intent).
- **HGNN attention** is normalised per cited paper, so it can't separate intents (it gives 1.0 / 1.0 / 1.0), and it's already its own term in the metric.
- **The Phase 4 award or Test-of-Time lists** are kept for held-out evaluation only.

## 5. Method

### 5.1 The quantity

> weight(k) = P(flagged influential | intent = k) / P(flagged influential | intent = Background)

In words: how much more (or less) often a citation of intent k is one where the cited work was actually used, compared with a Background citation.

### 5.2 The confounder: mention count, and why the naive version fails

S2's classifier relies heavily on how many times the cited paper is mentioned in the citing paper. In SciCite:

| Mentions per pair | Background: pairs (flag rate) | Method: pairs (flag rate) | Result: pairs (flag rate) |
|---|---|---|---|
| 1 | 1,710 (0.206) | 2,284 (0.257) | 1,061 (0.152) |
| 2 | 422 (0.225) | 100 (0.360) | 57 (0.421) |
| 3 | 222 (0.527) | 4 (0.500) | 1 (0.000) |
| 4 | 104 (0.865) | 1 | – |
| 5+ | 134 (0.813) | – | – |

What the table shows:
- **The flag rises steeply with mention count.**
- **Background pairs are mentioned far more often:** 1.76 times on average, against 1.05 for Method and Result. 17.7% of Background pairs have 3 or more mentions, against 0.2% for Method.
- **Ignoring mention count therefore makes Background look most influential.** Mention-level rates are Background 0.49, Method 0.32, Result 0.27. That's the reversal seen in the first look. It's an artefact of the confounder, not a property of intent.

### 5.3 The main estimate (fixed before the final run)

**Mantel–Haenszel (MH) risk ratio, stratified by SciCite split × mention count, on single-label pairs with 1–2 mentions.**

- **Stratify by mention count:** this compares intents only among pairs mentioned the same number of times, which removes the confounder.
- **Use only 1–2 mentions:** at 3 or more mentions there are 5 Method and 1 Result pairs in total, so there's nothing to compare Background against. Any model that "controls" for mention count there is extrapolating. This keeps 92.4% of single-label pairs (5,634 of 6,100).
- **Also stratify by split:** the three SciCite splits have different base flag rates. For Background, it's 0.19 in train, 0.14 in dev and 0.26 in test.
- **Use only single-label pairs:** a pair whose mentions carry different intents has no single intent. The alternative, "if any mention is Method, call it Method", is an arbitrary rule that favours Method.
- **Why MH and not regression:** MH is a standard, assumption-light way to combine stratum-level ratios into one risk ratio. It needs no model for how the flag depends on mentions, and its output is directly a ratio of probabilities, which is exactly what a weight is.

The MH risk ratio for intent k vs Background, over strata s (each with a_s pairs of intent k, b_s Background pairs and n_s = a_s + b_s), where key(k,s) is the number of intent-k pairs in stratum s that are flagged influential:

> RR_MH = Σ_s [key(k,s) · b_s / n_s] / Σ_s [key(bg,s) · a_s / n_s]

**Uncertainty:** 95% percentile bootstrap, 1,000 resamples of paper pairs (seed 0). This equals resampling citing papers, since they almost never repeat.

### 5.4 Contrast estimates (reported, not used as the default)

| Name | What it is | Why it's included |
|---|---|---|
| raw_pairs | Flag-rate ratio on all deduplicated pairs, no control (a mixed pair counts once under each label it carries) | Shows the size of the confounding |
| single_mention | Flag-rate ratio on pairs with exactly 1 mention | Simplest control: one stratum, no pooling |
| logit_or | Odds ratio from logit(flag ~ intent + log mentions + split) | Model-based control (300 bootstrap refits). An odds ratio, so further from 1 than a rate ratio |
| info_content | −log P(intent) / −log P(Background) | The rarity view: rarer intents get more credit. Measures rarity, not influence |
| per-split MH | The main estimate within each split | Checks whether the result holds in each split |

### 5.5 Why this is unambiguous and reproducible

- **One quantity, defined before the final run,** with every inclusion rule stated and justified in the script's docstring and in this report.
- **No tuning:** nothing is fitted to the metric's output or to any evaluation set.
- **Deterministic:** fixed seed, public data, one script.
- **Every alternative is reported next to the main estimate,** so a reader can see that the conclusion doesn't depend on picking a favourable method.
- **The script prints its conclusions from the numbers** (which side of 1 each CI lies, whether the hand-set value is inside the CI). Nothing is hardcoded.

### 5.6 What's new here

Weighting citations by intent has been done before, usually with weights set by hand. As far as we know, **estimating intent weights from an independent influential-citation signal, with the mention-count confounder controlled for, isn't standard** in the h-index-variant literature. Check this during related-work reading before claiming it in the paper. Either way, the defensible contribution is the procedure: an external signal, a confounder control, pre-specified inclusion rules and intervals.

## 6. What was run

```bash
cd semantic_hpfrac
python3 phase2_exps/derive_intent_weights.py          # ~30 s, writes the weight tables
python3 phase2_exps/plot_phase2.py                    # figure
python3 phase5_exps/phase5_sensitivity_analysis.py \
    --extra-policies phase2_exps/reports/phase2_policies.csv   # ranking check (pipeline test)
```

Outputs (in `phase2_exps/reports/` unless noted):

| File | Contents |
|---|---|
| `phase2_intent_weights.csv` | Every estimate × intent: weight, 95% CI, number of pairs |
| `phase2_policies.csv` | The derived weight sets, in the format the Phase 5 grid reads |
| `phase2_mention_strata.csv` | Flag rate by intent × mention count (the table in 5.2) |
| `phase2_weights_figure.png/.pdf` | Two-panel figure (section 9) |
| `phase5_exps/reports/phase5_sensitivity_*.csv` | Grid rerun including the derived weights |

## 7. Results

### 7.1 Weights (Background = 1.0; 95% bootstrap CI)

| Estimate | Pairs | Method | Result |
|---|---|---|---|
| **Main: MH, split × mentions** | 5,634 | **1.34 [1.21, 1.50]** | **0.88 [0.75, 1.02]** |
| Main, train only | 3,656 | 1.54 [1.33, 1.82] | 1.09 [0.89, 1.33] |
| Main, dev only | 350 | 1.62 [0.95, 3.05] | 0.92 [0.38, 1.85] |
| Main, test only | 1,628 | 1.07 [0.90, 1.27] | 0.55 [0.39, 0.75] |
| Single-mention pairs | 5,055 | 1.25 [1.11, 1.42] | 0.73 [0.61, 0.87] |
| Logistic odds ratio | 6,100 | 1.53 [1.36, 1.82] | 0.85 [0.68, 1.01] |
| Raw pairs (confounded) | 6,675 | 0.89 [0.83, 0.95] | 0.72 [0.66, 0.79] |
| Information content | 6,100 | 1.09 [1.02, 1.17] | 1.98 [1.88, 2.09] |
| *Hand-set (old)* | – | *1.50* | *1.20* |

Flag rates in the main set: Background 0.210, Method 0.262, Result 0.165.

### 7.2 Analysis

**1. Method citations reflect real use more often than Background ones. This is the core support for intent weighting.**
- At equal mention count, a Method citation is flagged influential about **34% more often** than a Background one.
- The CI [1.21, 1.50] is clearly above 1.
- Every confounder-controlled estimate agrees on the direction (MH 1.34, single-mention 1.25, logistic 1.53). Only the uncontrolled raw estimate disagrees, and section 5.2 shows why.
- This answers "why weight by intent at all?" with data.

**2. Result citations are *not* more influential than Background ones.**
- Main estimate 0.88; the CI [0.75, 1.02] includes 1 and excludes the hand-set 1.2.
- The single-mention estimate (0.73) and the test split (0.55) point below 1.
- So the old ordering **Method > Result > Background** isn't supported. The data says **Method > Background ≳ Result**.
- A plausible reading: Result citations often compare against or contrast with the cited work ("our results differ from X"). S2's classifier, trained on "uses or extends", may not count that as use. This is an interpretation, not something we tested.

**3. The hand-set Method weight was about right; the Result weight wasn't.**
- 1.5 sits at the upper edge of the Method CI.
- 1.2 is outside the Result CI.

**4. The splits disagree, and that must be reported.**
- Train and dev give Method about 1.5–1.6; test gives 1.07, with a CI that includes 1.
- The test split also has a higher Background flag rate (0.26 against 0.19 in train).
- We don't know why. SciCite's splits may have been sampled differently or drawn from different fields; check the SciCite paper.
- The pooled, split-stratified estimate is the most stable single number, but the paper should show the per-split rows (supplement at least) and say plainly that the Method effect is smaller on test.

**5. Information content gives a different answer by construction.**
- It ranks Result highest (1.98) only because Result is the rarest label.
- It's a useful contrast policy for the sensitivity grid, not a measure of influence.

**6. The choice of method moves the numbers, but not the main conclusion.**
- Among the controlled estimates, Method ranges from 1.25 to 1.53 and Result from 0.73 to 0.88.
- All of them put Method above 1 and Result at or below 1.

### 7.3 Ranking check (pipeline test only, not a finding)

The derived weights were added to the Phase 5 grid. It now has 8 policies × 5 λ values × 3 δ values = 120 configurations; the reference is the hand-set weights with λ = 0.18 and δ = 0.1.

| Policy (Method, Result, Background) | Paper τ vs hand-set (λ 0.18, δ 0.1) | τ range over λ, δ | Top-100 overlap: λ 0.18, δ 0.1 (minimum over grid) |
|---|---|---|---|
| derived-main (1.34, 0.88, 1) | 0.992 | 0.924–0.992 | 1.00 (0.96) |
| derived-info-content (1.10, 1.98, 1) | 0.984 | 0.918–0.984 | 1.00 (0.95) |
| equal (1, 1, 1) | 0.975 | 0.906–0.987 | 0.99 (0.90) |

**This says nothing yet about whether the weights matter:**
- On today's graph, 99.5% of Hop-0 papers have one Hop-1 citer, so paper scores can only be 0, 1 or 2. Almost everything is tied, and τ is high for any weights.
- The Hop-2 intents come from the old skewed model, and λ is a placeholder.
- Author τ is meaningless, because each author has one paper here.

The script and grid are ready; the numbers come from the reruns in section 10.

## 8. Limitations to state in the paper

1. **The signal is a proxy.** S2's flag is a trained classifier, not human ground truth. It leans on mention count (controlled for here) and may carry biases from its training data and field.
2. **It's one source, so we inherit its view of "influence".** It's mitigated by the contrasts and the Phase 4 check, not removed.
3. **SciCite's domains** (mostly computer science and biomedicine) may not represent every field.
4. **Mention counts are SciCite's.** SciCite samples citation sentences, so its per-pair count only approximates how often the paper is really mentioned. Residual confounding is possible.
5. **The splits disagree** (section 7.2, point 4).
6. **The weights are derived from how papers cite in general,** then applied to Hop-2 edges in our graph. That assumes the relation between intent and influence carries over.

## 9. In the paper: how much space, and which figures

**Method section, one subsection (about 0.3–0.4 page in LNCS):**
- 1 paragraph: the quantity (5.1), the signal and why it's independent, the confounder and the MH control (5.2–5.3), the inclusion rules.
- 1 small table (3–4 rows): Main, Single-mention, Raw (confounded), Hand-set, with Method and Result weights and CIs. Optionally the per-split rows, if space allows.
- Then 1 sentence: "We use the main estimate as the default; the rest are robustness checks."

**Results section (about 3–5 sentences, no new table):**
- In the ablation table (Phase 5), the intent weighting gets three rows: equal, hand-set, derived.
- In the main Phase 4 comparison: Semantic hp-frac with the derived weights is the main row.
- 1–2 sentences on sensitivity, with the final numbers from the reruns.

**Figures:**
- **Not required in the main text.** The table carries the result. Space in LNCS is tight, and the main figures should go to the Phase 4 results and the manipulation test.
- **Recommended for the supplementary material:** `phase2_weights_figure.pdf`.
  - **(a)** Flag rate by intent and mention count: shows *why* the naive estimate is wrong, in one picture.
  - **(b)** Forest plot of every estimate with CIs, against Background = 1 and the old hand-set values: shows that the conclusion doesn't depend on the method.
- If the paper has room, **panel (a) on its own** is the one to put in the main text, because it explains the confounder control better than words.

**Draft method paragraph** (adjust to the final default the team agrees on):

> *Intent weights.* Rather than fixing the weights by hand, we estimate how often a citation of each intent reflects actual use of the cited work, using Semantic Scholar's influential-citation flag [Valenzuela et al., 2015] as an independent signal, on the gold-labelled SciCite corpus collapsed to 6,675 citing–cited pairs. Because the flag depends strongly on how often the cited paper is mentioned, and Background citations are mentioned more often (1.76 vs 1.05 mentions per pair), we compare intents only among pairs with the same number of mentions and the same SciCite split, and combine the strata with a Mantel–Haenszel risk ratio (single-label pairs with 1–2 mentions, n = 5,634; 95% bootstrap CIs). Relative to Background, Method citations are flagged 1.34× as often [1.21, 1.50], while Result citations are not distinguishable from Background (0.88 [0.75, 1.02]). We therefore set w_method = 1.34, w_result = 0.88 and w_background = 1. Alternative estimators agree on this ordering (Table X); the Method effect is smaller on SciCite's test split (1.07 [0.90, 1.27]).

## 10. What's left (outside Phase 2)

| When | What | Command or owner |
|---|---|---|
| Now | Team agrees on the default (1.34 / 0.88 / 1.0, or a rounded version such as 1.3 / 1.0 / 1.0). Then update `core/metrics.py` FULL. | Team |
| After Phase 1 | Rerun the sensitivity grid with the new predictions and λ | `phase5_sensitivity_analysis.py --predictions <file> --lam <λ> --extra-policies phase2_exps/reports/phase2_policies.csv` |
| After Phase 3/4 | Held-out comparison on the award / Test-of-Time pairs: (1) standard hp-frac, (2) Semantic hp-frac with equal weights, (3) with the hand-set weights, (4) with the derived weights. If (4) beats (1) and (2), intent weighting improves the metric, with weights chosen without seeing the test. | Phase 4 owner |
| Optional, after Phase 3/4 | Tune/test sweep: pick weights on one ground-truth set, test once on a different one. If the tuned weights land near the derived ones, that's strong support. | Only if there's enough ground truth to split |

Phase 2 doesn't need to be redone after Phase 1. The weights come from SciCite's gold labels and S2's flag, and Phase 1 changes neither.
