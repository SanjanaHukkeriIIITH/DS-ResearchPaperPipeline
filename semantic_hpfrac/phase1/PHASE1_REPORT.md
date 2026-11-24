# Phase 1 report: retraining and evaluating the citation-intent model

Status: done (Nov 23). Open items are in section 12.
Branch: `phase1-classifier` (local, built on `phase0-core-metrics`).
Code: `phase1/` (`crawl.py`, `build_graph.py`, `model.py`, `train.py`, `finetune_scibert.py`, `summarize.py`, `analyze.py`).
Outputs: `data/phase1/` (not in git; see section 7.4 for the file list).

---

## 1. Goal

Semantic hp-frac needs three things from a model:
1. **A citation intent (Background, Method or Result) for every Hop-2 edge.** The metric's intent weights act on these edges.
2. **The decay rate λ**, used in exp(−λ·Δt).
3. **An attention weight per edge**, the attention term in the metric.

The April model supplied all three, but the CIKM reviews and our own audit showed it could not be trusted (section 2). Phase 1 rebuilds it so that each of the three is produced by a procedure a reviewer can check, and measures how good the classifier is with a standard, held-out evaluation.

It's done when we have:
1. a graph built from all three official SciCite splits, with edges pointing the right way;
2. a model whose test score is measured once, on SciCite's official test split, after choosing everything on dev;
3. an ablation of every model component (graph, decay, authors, Hop-2), over 5 seeds;
4. a per-section analysis (Review 1 asked how Discussion-section citations behave);
5. a learned λ and an exported predictions file that Phase 2 and Phase 5 can read unchanged.

**Out of scope:**
- **Intent weights:** set by Phase 2.
- **Whether Semantic hp-frac ranks researchers better:** tested by Phase 4.
- **Metric ablations and the manipulation test:** Phase 5.

## 2. Why this was needed

### 2.1 What the reviewers said

- **"Results are inconsistent with the stated method."** For example, attention is "supervised against" labels that don't exist.
- **"No ablations, no baselines."** The 96% accuracy had nothing to compare against.
- **"The 2-hop expansion is unmotivated."**
- **"Effects of the Discussion section on intent are not analysed."**

### 2.2 What our audit of the April pipeline found

| Problem in the April pipeline | Effect | Fixed in Phase 1 by |
|---|---|---|
| Labelled edges were built **reversed** (cited → citing) in `a_data_prep_scaled.py` | Messages flowed the wrong way; "Hop-1 aggregates from Hop-2" was not what the code did | Edges point citing → cited; PyG source→target flow means a paper aggregates from its citers |
| Hop-1 CSV columns were **swapped** (`hop0_id` held the citing paper) | Layer labels wrong throughout; confirmed by years (citing papers a median 6 years newer) | `core/loaders.py` renames; `build_graph.py` reads SciCite directly |
| **Only the train split** was in the graph (4,689 train edges + 2 dev) | No dev or test evaluation was possible | All 11,020 SciCite examples, each edge tagged with its split |
| The reported **96% was train accuracy** on about 164 edges (`training_logs.csv`) | Not a measure of anything | Official test split, scored once |
| Hop-2 citers crawled **only for train-split papers** | Any dev/test evaluation would run on a different graph from training | New crawl of 2,382 dev/test citing papers (section 4.2) |
| Decay **multiplied** the attention logit: score × e^(−λΔt) | A negative score gets *closer to zero* with age, so old citations of disliked papers gain weight: decay ran backwards for half the edges | Decay is subtracted in the logit (section 5.2) |
| Paper says attention is "directly supervised" | No attention labels exist; the code didn't do it either | Claim removed; attention is learned only through the intent loss |
| Δt clamped by forcing cited year = citing year − 1 | Real gaps replaced by 1 whenever the order looked wrong | Real gaps; missing ones filled with the per-hop median and flagged |
| No author nodes, although the paper describes them | Paper and code disagree | Author nodes and author → paper edges added |
| Paper describes putting the **citation sentence and section header into the node text** of citing papers | Section header is a near-label (96% of Methods-section citations in the test split are Method), and a paper cites many works, so one sentence in its node text leaks into its other edges | Node text is title [SEP] abstract only; the sentence is an edge feature only |
| April model labelled **77% of Hop-2 edges Method** (SciCite gold: 28%) | The intents fed to the metric were badly skewed | New predictions (section 8.6) |

## 3. Terms

- **Hop-0:** the cited papers in SciCite (6,456).
- **Hop-1:** the citing papers in SciCite (6,625). Every SciCite example is one Hop-1 → Hop-0 citation sentence with a gold intent.
- **Hop-2:** papers that cite a Hop-1 paper (186,165). No gold intent.
- **Labelled edge:** one SciCite example. **Hop-2 edge:** one Hop-2 → Hop-1 citation.
- **Macro-F1:** the mean of the per-class F1 over Background, Method and Result. It is SciCite's standard measure and treats the rare Result class as equal to the others.

## 4. Data

### 4.1 SciCite (labels and splits)

`scicite_raw_data/scicite/{train,dev,test}.jsonl` (Cohan et al., 2019).

| | Train | Dev | Test | Total |
|---|---|---|---|---|
| Examples (citation sentences) | 8,243 | 916 | 1,861 | 11,020 |
| Background | 58.7% | 58.7% | 53.6% | |
| Method | 27.8% | 27.8% | 32.5% | |
| Result | 13.5% | 13.4% | 13.9% | |

- There are 6,675 unique citing–cited pairs. A pair with several sentences keeps every sentence as its own edge, with its own label and split.
- **We keep the official splits as they are.** Only 2 sentences repeat across splits, so there is no leakage to fix, and using the official splits makes our numbers comparable with published ones.
- The test split has more Method citations than train (32.5% vs 27.8%). That comes from SciCite, not from us.

### 4.2 Crawl (Semantic Scholar API)

`phase1/crawl.py`:
- **Hop-2 citers** for the 2,382 citing papers that had none from the April crawl, which were the dev/test-split papers. The fields are the same as April's (contexts, intents, title, abstract, year, authors), with the same cap of 50 citers per paper.
  - The crawl returned 57,080 citer–paper pairs; 1,858 of the 2,382 papers have at least one citer.
- **Metadata and authors** for all 13,081 SciCite papers via the batch endpoint. Semantic Scholar found 13,012; the other 69 have no record.
- **Robustness:**
  - The crawl saves a checkpoint after every paper, so it can stop and restart without losing work.
  - Network outages and HTTP 429 rate limits are waited out rather than counted as failures.
  - A paper that keeps failing for any other reason is skipped, left unmarked and retried on the next run.
  - In the end no paper was skipped.
- The API key is read from the environment variable `S2_API_KEY` and is never stored in code.

### 4.3 Graph (`phase1/build_graph.py` → `data/phase1/graph.pt`)

| | Count |
|---|---|
| Paper nodes | 199,246 (Hop-0 6,456 · Hop-1 6,625 · Hop-2 186,165) |
| Author nodes | 63,642, on 12,940 Hop-0/Hop-1 papers (69,377 author → paper edges) |
| Labelled citation edges | 11,020 (train 8,243 · dev 916 · test 1,861) |
| Hop-2 citation edges | 188,084 (unlabelled) |
| Hop-2 edges with a citation sentence | 43.2% |
| Hop-1 papers with ≥ 1 Hop-2 citer | 6,101 (92%); 35% are at the 50-citer cap |
| Δt missing (filled with per-hop median) | Hop-1 2.7%, Hop-2 0.7% |

**Hop-2 coverage is now the same in every split.** This is what makes the graph models' test scores valid:

| Split | Citing papers | With Hop-2 citers | Median Hop-2 citers |
|---|---|---|---|
| Train | 4,664 | 92% | 28 |
| Dev | 817 | 91% | 28 |
| Test | 1,845 | 92% | 30 |

**Features:**
- **Paper nodes:** the frozen SciBERT (`allenai/scibert_scivocab_uncased`) [CLS] vector of `title [SEP] abstract`, up to 512 tokens.
  - 137,750 April embeddings were reused where April had real text; 61,496 papers were embedded fresh.
- **Edge features:** the frozen SciBERT [CLS] vector of the citation sentence, up to 128 tokens.
  - Hop-2 edges without a sentence get the fixed placeholder "Citation context missing.", the same as April.
  - The `has_context` flag marks those edges.
- **Author nodes:** the mean embedding of the author's papers in the graph.
- **Δt:** citing year minus cited year. Missing values are filled with the per-hop median and flagged; values are clipped at 0.
- **Section:** SciCite's `sectionName`, mapped to introduction / related work / methods / results / discussion / other. It is used **only for analysis, never as a model input**.

**Author caveat:** Hop-2 papers get no author nodes, because the April crawl didn't collect Hop-2 authors for the train split. Including them only for dev/test would make the splits differ.

## 5. Method

### 5.1 Model (`phase1/model.py`)

One round of heterogeneous message passing, then an edge classifier.

1. **Projection:** h⁰ = ReLU(W_p x) for papers and a⁰ = ReLU(W_a x) for authors; hidden size 64.
2. **Citation convolution (TemporalGAT):** each paper i aggregates from the papers j that cite it:

   h_i = W_self h⁰_i + Σ_j α_ij W_v h⁰_j

   So a Hop-1 paper aggregates from its Hop-2 citers, and a Hop-0 paper from its Hop-1 citers.
3. **Author convolution** (in the full model): SAGE mean aggregation of author states into each paper, added to h_i. Then ReLU.
4. **Edge classifier:** for a citation i → j, the input is [h_i ‖ h_j ‖ SciBERT(sentence) ‖ Δt/10] (897 dimensions). It goes through dropout (0.5), a 128-unit ReLU layer, dropout, and then 3 logits.

### 5.2 The attention and decay (the fix)

For a citation from j into i:

- **Content score:** c_ij = ⟨W_q h_i ⊙ W_e a_ij, W_k h_j⟩ / √d
- **Logit:** s_ij = c_ij − |λ|·Δt_ij
- **Attention:** α_ij = softmax over the citers j of i of s_ij

So the weight before normalisation is exp(c_ij) · exp(−|λ|Δt_ij). The decay is the same multiplicative e^(−λΔt) whatever the sign of the content score.

We checked this on a toy graph: with equal content scores, two citers 10 years apart get an attention ratio of exactly e^(−0.2·10) = 0.1353 at λ = 0.2.

The model keeps two attention values per edge:
- **`alpha_with_decay`:** what the model uses.
- **`alpha_content`** (exported as `raw_importance`): the same softmax with the decay term removed.

The metric applies decay itself (`core/metrics.py`), so it reads `raw_importance` to avoid applying decay twice.

### 5.3 Training (`phase1/train.py`)

- **Transductive setup.** The whole graph is present in every forward pass: all nodes, all edges and all citation sentences, including those of dev and test edges. **Only labels are hidden:** the cross-entropy loss uses train-split edges only.
  - This is the standard semi-supervised setting. The MLP baseline sees the same sentence for the edge it classifies, so the comparison is fair.
- **Optimiser:** Adam, learning rate 1e-3, weight decay 1e-4, gradient clipping at 1.0, full batch.
- **Training length:** up to 300 epochs; stop after 30 epochs without a dev improvement.
- **Model selection:** **keep the epoch with the best dev macro-F1, then score test once.**
- **Seeds:** 0–4 for every variant.
- **Hardware and time:** Apple M4 Pro (MPS). Each run takes 9–30 s, about 8 minutes for all 25.

### 5.4 Variants (ablation)

| Variant | Graph conv | Decay | Authors | Hop-2 edges | Question it answers |
|---|---|---|---|---|---|
| `mlp` | none | – | – | – | How far do frozen sentence + paper features go on their own? |
| `gat` | edge-aware attention | no | no | yes | Does citation-neighbourhood context help? |
| `temporal_gat` | as above | learned λ | no | yes | Does time decay help? |
| `full` | as above | learned λ | yes | yes | Do authors help? (the model in the paper) |
| `full_no_hop2` | as above | learned λ | yes | **no** | Does the 2-hop expansion help? |

**Reference row: `scibert_finetuned`** (`phase1/finetune_scibert.py`).
- **Setup:** SciBERT fine-tuned end to end on the sentence alone. Learning rate 2e-5, 4 epochs, batch size 16, 10% warmup, epoch chosen on dev, 3 seeds.
- **Purpose:** it checks that our evaluation reproduces the published SciCite number, and shows the gap between frozen and fine-tuned features.

## 6. Why the results can be trusted

Every number in section 8 comes from a setup that leaves no room for a "train accuracy reported as test accuracy" mistake:

1. **Official splits, unchanged.** The numbers are comparable with the literature.
2. **Test is touched once per run.** The checkpoint is chosen on dev macro-F1, and test is scored once with that checkpoint. No hyper-parameter was tuned on test.
   - All variants share one hyper-parameter setting, chosen before the runs and not tuned per variant.
3. **The reference row reproduces the published result.** Fine-tuned SciBERT gets 85.2 ± 0.3 macro-F1, against about 85.5 reported by Beltagy et al. (2019). If our splits, labels or metric were wrong, this number would be off.
4. **Five seeds per variant, with spreads.** Differences are also tested twice: across seeds (Welch t-test) and with a paired bootstrap over test examples (section 8.2).
5. **The splits look the same to the model.** Hop-2 coverage is 91–92% in each split (section 4.3), so the graph models aren't scored on a different kind of graph from the one they were trained on.
6. **No label information in the features.**
   - Node text is title and abstract only.
   - The section header is not an input.
   - Test labels never enter a loss or a selection.
7. **Edge direction and decay checked on a toy graph.** The check in section 5.2 confirms the decay ratio is exactly e^(−λΔt). It was run by hand, not as a committed unit test.
8. **Everything is reproducible.** The commands are in section 7, and the per-run rows are in `runs.csv`.

**What is still uncertain** is stated where it comes up:
- λ varies across seeds (section 8.5).
- 57% of Hop-2 edges have no sentence (section 8.6).
- About 20 test sentences have a wrongly mapped section (section 8.4).

## 7. What was run, and how

All commands are run from `semantic_hpfrac/`, using the conda `base` environment (Python 3, torch 2.9.1, torch_geometric 2.7.0, transformers 5.5.4).

### 7.1 Crawl (about 2 days, limited by API rate limits)
```
export S2_API_KEY=...            # in ~/.zshrc, never in code
python3 -u phase1/crawl.py >> data/phase1/crawl.log 2>&1
```

### 7.2 Graph (embeds 61,496 papers and the unique citation sentences with SciBERT on MPS)
```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 phase1/build_graph.py
```

### 7.3 Models and tables
```
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 phase1/finetune_scibert.py --seeds 0 1 2
cd phase1 && python3 train.py --variants all --seeds 0 1 2 3 4 && cd ..
python3 phase1/summarize.py      # table_ablation.csv, table_sections.csv
python3 phase1/analyze.py        # results/analysis/*.csv
cd phase1 && python3 train.py --export full    # predictions for Phase 2/5
```

### 7.4 Output files (`data/phase1/`)

| File | Contents |
|---|---|
| `graph.pt`, `edges.parquet`, `papers.parquet` | Graph and its edge and paper tables |
| `papers_meta.jsonl`, `hop2_new.jsonl`, `hop2_done.txt` | Raw crawl output |
| `results/runs.csv` | One row per (variant, seed): dev/test macro-F1, accuracy, per-class F1, λ, epochs |
| `results/sections.csv` | Test scores per citation section, per (variant, seed) |
| `results/table_ablation.csv`, `table_sections.csv` | Paper tables |
| `results/analysis/*.csv` | Significance tests, confusion matrices, Hop-2 context split, attention, time gaps, λ |
| `results/best_<variant>.pt` | Checkpoint of the seed with the best dev score |
| `results/edge_predictions_phase1.parquet` | Predictions for every edge (section 9) |
| `results/superseded/` | Earlier fine-tune rows saved before `sections.csv` gained columns; not used |

## 8. Results and analysis

### 8.1 Main ablation table (test split, mean ± SD over seeds)

| Model | Seeds | Dev macro-F1 | **Test macro-F1** | F1 Background | F1 Method | F1 Result | λ |
|---|---|---|---|---|---|---|---|
| SciBERT fine-tuned, sentence only (reference) | 3 | 83.5 ± 0.7 | **85.2 ± 0.3** | 88.3 ± 0.1 | 85.8 ± 0.4 | 81.5 ± 1.3 | – |
| Frozen SciBERT + MLP (no graph) | 5 | 80.3 ± 0.6 | **84.0 ± 0.3** | 87.8 ± 0.2 | 85.5 ± 0.4 | 78.9 ± 0.5 | – |
| + edge-aware GAT (no decay) | 5 | 79.3 ± 0.5 | 83.6 ± 0.3 | 87.3 ± 0.3 | 85.8 ± 0.4 | 77.7 ± 0.8 | – |
| + temporal decay (TemporalGAT) | 5 | 79.4 ± 0.5 | 83.5 ± 0.5 | 87.4 ± 0.4 | 85.6 ± 0.4 | 77.6 ± 0.9 | 0.107 |
| + author edges (full HGNN) | 5 | 79.7 ± 0.3 | 83.2 ± 0.6 | 86.9 ± 0.8 | 85.2 ± 0.8 | 77.7 ± 0.5 | 0.125 |
| Full HGNN without Hop-2 edges | 5 | 79.3 ± 0.3 | 83.8 ± 0.7 | 87.6 ± 0.5 | 85.7 ± 0.6 | 78.2 ± 1.1 | 0.083 |

Test accuracy runs from 85.0% (full) to 85.8% (MLP); fine-tuned SciBERT gets 86.5%.

### 8.2 Are the differences real?

**Across seeds** (Welch t-test against the MLP, 5 vs 5 runs; 3 for the reference):

| Variant | Δ test macro-F1 vs MLP | p |
|---|---|---|
| SciBERT fine-tuned | +1.2 | 0.007 |
| GAT | −0.4 | 0.07 |
| TemporalGAT | −0.5 | 0.12 |
| Full HGNN | −0.8 | 0.047 |
| Full without Hop-2 | −0.2 | 0.53 |

**Paired bootstrap on the 1,861 test examples** (best-dev checkpoint of each variant against the best MLP, 1,000 draws):

| Variant | Δ macro-F1 | 95% CI |
|---|---|---|
| GAT | −0.3 | [−1.5, +0.8] |
| TemporalGAT | +0.6 | [−0.7, +1.8] |
| Full HGNN | −0.8 | [−2.1, +0.3] |
| Full without Hop-2 | −0.1 | [−1.4, +1.3] |

**Reading:**
- **No graph variant beats the no-graph MLP.** Every bootstrap interval includes 0.
- **The full HGNN is slightly worse.** It is significant across seeds at p = 0.047, but not in the paired bootstrap. Reading it as about equal to the MLP, or slightly below it, is fair. Claiming it is better is not.
- **Fine-tuning SciBERT is the only thing that clearly helps** (+1.2, p = 0.007).

### 8.3 Why the graph doesn't help, and where it comes closest

**1. The sentence carries nearly all the signal.** Intent is a property of how *this sentence* talks about the cited paper. The citing and cited papers' other citers say little about it.

**2. The attention is close to uniform.** On Hop-2 edges, the content attention of a citer is within about ±5% of 1/(number of citers) on average. Its normalised entropy per cited paper has a median of 1.000 and a 10th percentile of 0.999, where 1 means exactly uniform. So the convolution is close to plain mean pooling of the citers, which is little more than a topic summary of the neighbourhood.

**3. Where there is context, the graph catches up but no more.** Test macro-F1 by how many Hop-2 citers *with a sentence* the citing paper has:

| Hop-2 citers with context | n | MLP | GAT | TemporalGAT | Full | Full without Hop-2 |
|---|---|---|---|---|---|---|
| 0 | 192 | 79.5 | 79.7 | 79.6 | 79.7 | 78.9 |
| 1–9 | 649 | 83.6 | 81.9 | 84.1 | 83.0 | 83.6 |
| 10+ | 1,020 | 84.5 | 85.1 | 85.2 | 83.4 | 84.5 |

- With 10 or more context citers, GAT and TemporalGAT are 0.6–0.7 above the MLP.
- That is the only place they lead, and the lead is well inside the noise in section 8.2. It is a hint, not a finding.

**4. Errors are the same for every model.** Test confusion matrices (rows are gold, columns are predicted):

| MLP | Background | Method | Result |
|---|---|---|---|
| **Background** (997) | 881 | 47 | 69 |
| **Method** (605) | 100 | 487 | 18 |
| **Result** (259) | 31 | 5 | 223 |

| Full HGNN | Background | Method | Result |
|---|---|---|---|
| **Background** (997) | 848 | 71 | 78 |
| **Method** (605) | 88 | 505 | 12 |
| **Result** (259) | 34 | 5 | 220 |

- The main error is **Method ↔ Background**: a method is mentioned, but in passing.
- Second is **Background → Result**: background statements of findings ("X showed that …").
- The full model shifts about 30 Background predictions to Method. It gains Method recall and loses Background precision, which comes out about even.

**Implication for the paper:** the HGNN should not be sold as a better intent classifier. Its role in the pipeline is to provide λ and the edge attention for the metric, and to label Hop-2 edges, which SciCite doesn't cover, at close to fine-tuned accuracy. A defensible alternative is to label Hop-2 edges with the fine-tuned SciBERT, which is 1.2 points better, and keep the HGNN only for λ. This is a team decision (section 12).

### 8.4 Per-section analysis (Review 1, point 3)

Test intent mix and macro-F1 by citation section, as a mean over seeds:

| Section | n | % Background | % Method | % Result | SciBERT-ft F1 | MLP F1 | Full F1 | Accuracy (Full) |
|---|---|---|---|---|---|---|---|---|
| Discussion | 778 | 68 | 3 | 29 | 73.8 | 75.2 | 72.1 | 85.9 |
| Results | 400 | 60 | 35 | 5 | 80.6 | 72.6 | 74.7 | 83.5 |
| Methods | 377 | 4 | 96 | 0 | 43.6* | 43.2* | 44.1* | 88.3 |
| Other / unknown | 219 | 62 | 32 | 5 | 76.3 | 76.8 | 72.7 | 79.5 |
| Introduction | 84 | 92 | 6 | 2 | 62.7* | 40.5* | 45.0* | 85.7 |
| Related work | 3 | – | – | – | – | – | – | – |

\* Macro-F1 isn't meaningful when one class is 92–96% of the section: one or two errors on the rare class decide the score. Read the accuracy column for these rows.

**Findings:**

**1. Result citations live in Discussion sections.** 224 of the 259 test Result citations (86%) are there, and 29% of Discussion citations are Result. That makes Discussion the hardest section for the Background/Result boundary: "our finding agrees with X" (Result) against "X found that …" (Background).
- Discussion still scores 72–75 macro-F1 and 86–88% accuracy, so the classifier handles it, but it is the main source of Result errors.
- This answers the reviewer: Discussion citations are analysed. They are mostly where Result intent comes from, and they are classified at close to the overall accuracy.

**2. Results sections are mostly Background** (60%), not Result (5%). Authors cite prior work there to frame their numbers. Fine-tuned SciBERT does markedly better here (80.6 against 72.6–74.7), the largest gap between frozen and fine-tuned models in any section.

**3. Methods sections are almost all Method** (96%), and accuracy there is the highest (88%).

**4. Section is strongly tied to intent.** This is why the section header must not be a model input. The April design (the header in the node text) would have learned the section as a stand-in for the label.

**Caveat:** our mapping sends section names containing "experiment" to Results. About 20 test sentences come from "experimental setup/design/setting" sections, which are really Methods. They are counted under Results, which accounts for part of that section's 35% Method share. The effect on the table is small, and it doesn't change any finding.

### 8.5 The learned decay λ

| Variant | λ, mean ± SD over 5 seeds | Range | Half-life ln2/λ |
|---|---|---|---|
| TemporalGAT | 0.107 ± 0.022 | 0.081–0.140 | 6.5 years |
| Full HGNN | 0.125 ± 0.020 | 0.107–0.157 | 5.6 years |
| Full without Hop-2 | 0.083 ± 0.015 | 0.066–0.105 | 8.3 years |
| Exported (full, best-dev seed) | 0.131 | | 5.3 years |
| Old placeholder | 0.18 | | 3.9 years |

The gaps it acts on: Hop-1 median Δt is 5 years (IQR 3–10, 90th percentile 16); Hop-2 median is 7 years (IQR 4–11, 90th percentile 15).

**Reading:**
1. **λ is consistently positive and moderate.** Every seed of every variant lands between 0.07 and 0.16, a half-life of roughly 4–10 years. At the typical Hop-2 gap of 7 years, a citation keeps e^(−0.131·7) ≈ 40% of the weight of a same-year citation.
2. **The old 0.18 was too steep.** It gave 28% weight at 7 years.
3. **λ is not pinned down precisely.** It varies by ±20% across seeds and depends on the variant: it is lower without Hop-2 edges, where Hop-1 gaps dominate.
   - λ is learned because it helps the intent loss, not because it was fitted to citation ageing directly. And the attention it acts on matters little for that loss (section 8.3).
   - So **the paper should present λ as a range, about 0.08–0.16, centred near 0.13, and Phase 5 should sweep that range.** It should not be presented as a precisely measured citation half-life.
4. **Decay is what makes the attention non-uniform.** The exported attention with decay correlates strongly with age (Spearman ρ = −0.66 against Δt). The content-only attention barely does (ρ = 0.06).

### 8.6 What the model says about Hop-2 citations (what the metric will use)

Predicted intents in the exported file:

| Edges | Background | Method | Result |
|---|---|---|---|
| Hop-1 (gold-labelled SciCite) | 57.4% | 29.2% | 13.3% |
| Hop-2 with a citation sentence (43%) | 76.8% | 16.5% | 6.7% |
| Hop-2 without a sentence (57%) | 99.4% | 0.6% | 0% |
| *April model, Hop-2 (for comparison)* | | *77%* | |

**Findings:**

**1. The April model's 77% Method was an artefact.** With a classifier that scores 83–84 macro-F1 on held-out data, Hop-2 citations with a sentence are mostly Background (77%). That is plausible: later papers mostly cite a work in passing.

**2. Edges without a sentence default to Background.** The model is reading the placeholder text, not the citation, so for these edges "Background" means "unknown".
- The predictions file flags them with `has_context = False`. Phase 2/5 should decide explicitly how to treat them: either intent weight 1.0, which is the same as Background under our convention, or a separate "unknown" category.
- Under the current convention (Background = 1.0) the two choices give the same metric value. If the team ever weights Background below 1, they stop being the same.

**3. The intent weights only change scores on the 43% of Hop-2 edges that have text.** That limits how much Phase 2's weights can move rankings, and it should be said in the paper.

**4. Attention per intent is flat.** Attention × in-degree averages 0.97–0.98 for Background, Method and Result edges with context (1.0 would be uniform). The attention term does not reward Method citations, so the intent weight is the only intent-dependent part of the metric. This matches what Phase 2 found on the April model.

## 9. Handoff to Phase 2 and Phase 5

**File:** `data/phase1/results/edge_predictions_phase1.parquet`, covering all 199,104 edges. It is not in git; share it directly.

| Column | Meaning |
|---|---|
| `citing_paper_id`, `cited_paper_id` | Same names as the April file, so `--predictions` works unchanged |
| `hop` | 1 = labelled SciCite edge, 2 = Hop-2 edge |
| `split`, `gold_intent`, `section` | SciCite split and label (Hop-1 only) |
| `predicted_intent`, `p_background`, `p_method`, `p_result` | Model output |
| `raw_importance` | Content attention, **decay removed**, normalised over the cited paper's citers |
| `alpha_with_decay` | The attention the model actually used |
| `delta_t`, `delta_t_missing` | Time gap and whether it was filled |
| `has_context` | False for the 57% of Hop-2 edges without a citation sentence |
| `learned_lambda` | 0.131 |

**Rerun command:**

`--predictions data/phase1/results/edge_predictions_phase1.parquet --lam 0.131`

Also sweep λ over about 0.08–0.16 (section 8.5).

**Things to know before using the file:**
- `raw_importance` × in-degree is about 1 ± 0.05. Under `core/metrics.py`'s rescaling, (α·deg + δ)/(1 + δ), the attention term is therefore close to 1 for nearly every edge. **Expect the "minus attention" ablation in Phase 5 to change almost nothing.** That would be a real finding, not a bug.
- **Hop-2 citers are capped at 50 per paper,** and 35% of Hop-1 papers hit the cap, so S(c) is truncated for highly cited papers. Phase 5 should state this as a limitation.

## 10. What the paper needs to change

| Current paper text | Change |
|---|---|
| §3.1 "Hop-1 … ground-truth annotations"; node text "inject[s] … the precise verbatim citation sentence and section headers" | Node text is title + abstract. The sentence is an edge feature. Section is never an input. |
| §3.2 "attention weights (α) … are directly supervised" | Remove. Attention is trained only through the intent loss. |
| §3.3 α^decayed = α^raw · exp(−\|λ\|Δt) | Replace with the additive logit s_ij = c_ij − \|λ\|Δt (section 5.2), and say why: the product reverses the decay for negative scores. |
| §3.3 "the network … learns the effective citation half-life" | Soften. λ ≈ 0.13 (range 0.08–0.16 across seeds and variants) is learned through the intent loss; report it as a range. |
| §3.4 w = w_intent · (α + δ) with α including decay | w = w_intent · exp(−\|λ\|Δt) · (α·deg + δ)/(1 + δ), with decay applied once, as in `core/metrics.py`. |
| Classification accuracy claims (96%) | Replace with the section 8.1 table. |
| "2-hop expansion captures structural context" (as a classifier claim) | Not supported for classification: without Hop-2, 83.8 against 83.2 with. Motivate Hop-2 by the *metric* (hp-frac is defined over two hops) and test it in Phase 5 (1-hop against 2-hop rankings). |

## 11. In the paper: how much space, and which figures

The venue format is ACM two-column (CIKM). Estimates are in columns; one page is two columns.

### Method section (about 0.5 column in total, mostly rewriting existing text, not adding)
- **Graph construction** (§3.1): 1 short paragraph covering the corrected direction, all three splits, node text as title + abstract, and the Hop-2 crawl for every split. *About 6–8 lines.*
- **TemporalGAT** (§3.3): replace the decay equation and add 2 sentences on why. *Net change about +3 lines.*
- **Training protocol:** 1 paragraph covering the official splits, transductive setup with loss on train edges only, dev-based checkpoint selection, single test evaluation, and 5 seeds. *About 5–6 lines.* This paragraph answers "results inconsistent with method", so keep it.

### Results section (about 0.5–0.75 column, plus one table)
- **Table: intent classification ablation (required).** This is section 8.1 with fewer columns: Model | Test macro-F1 | F1 B / M / R | λ. Six rows, about 1/3 of a column. It answers "no ablations, no baselines".
- **Text, 1 paragraph:**
  - Our setup reproduces the published fine-tuned SciBERT score.
  - Graph components do not improve intent classification; give the bootstrap CI.
  - The model's role is to supply λ and Hop-2 labels.
  - State the λ range.
- **Per-section analysis, 1 paragraph, no table needed in the main text:** 86% of Result citations are in Discussion, and Discussion F1 and accuracy are given. Put the full section table in the appendix or supplement.

### Figures

**None is strictly required:** the ablation table carries the main result. If space allows, in order of value:

1. **Decay figure (recommended for the main text if the paper keeps λ as a contribution).**
   - The curve e^(−λΔt) for the exported λ, with a band over the seed range (0.08–0.16) and the old 0.18 as a dashed line.
   - The Hop-2 Δt distribution as a histogram underneath.
   - It shows in one picture what weight a typical citation actually gets, and how uncertain λ is.
2. **Per-section figure (supplement).**
   - Stacked bars of the intent mix per section.
   - Points for macro-F1 or accuracy per section, MLP vs full vs fine-tuned.
   - It makes the Discussion → Result finding visible.
3. **Pipeline/architecture figure (update the existing one if the paper has it).**
   - Arrows citing → cited, messages flowing from citers to the cited paper.
   - No attention-supervision arrow.
   - Node text: title + abstract.
   - An existing figure with the old direction or the supervision arrow must be fixed, because a reviewer will compare it with the text.

Not worth a figure: confusion matrices (one sentence suffices) and the attention uniformity result (one sentence, plus the Phase 5 "minus attention" row).

### Draft text

> *Intent classifier.* We rebuild the citation graph from all three official SciCite splits (11,020 citation sentences; 8,243/916/1,861), with edges pointing from citing to cited paper and Hop-2 citers crawled for every split (92% of citing papers in each split have at least one). Paper nodes are frozen SciBERT embeddings of title and abstract; the citation sentence is an edge feature; section headers are never used as input. The model is trained transductively: all edges take part in message passing, but the loss uses training labels only. We select the checkpoint on dev macro-F1 and evaluate the test split once, over five seeds.

> *Results.* Fine-tuned SciBERT on the sentence alone reaches 85.2 ± 0.3 test macro-F1, matching the published 85.5, which confirms the evaluation setup. With frozen features, a no-graph classifier reaches 84.0 ± 0.3. Adding citation-graph attention, temporal decay, author edges or Hop-2 edges does not improve on it (83.2–83.8; paired bootstrap CIs against the no-graph model all include zero). Intent is therefore determined almost entirely by the citation sentence, and we use the graph model for what the metric needs: labels for Hop-2 citations and the decay rate λ, which is learned at 0.13 (0.08–0.16 across seeds and variants; half-life about 5 years).

> *Section analysis.* Result-intent citations are concentrated in Discussion sections (86% of test Result citations; 29% of Discussion citations), which makes Discussion the main locus of Background/Result confusion; the classifier still reaches 86–88% accuracy there.

## 12. Open items

| Item | Who | Notes |
|---|---|---|
| Push `phase1-classifier` and send the predictions file to the Phase 2/5 owners | Sanjana | The data file stays out of git |
| Rerun the Phase 2 sensitivity grid and the Phase 5 experiments with the new predictions, `--lam 0.131`, and a λ sweep over 0.08–0.16 | Phase 2/5 owners | Section 9 |
| Decide how Hop-2 edges without a sentence are treated (`has_context = False`) | Team | Same result while Background = 1.0 |
| Decide which classifier labels Hop-2 edges for the final metric: HGNN (current file) or fine-tuned SciBERT (+1.2 F1) | Team | Fine-tuned SciBERT would need an export script; λ would still come from the HGNN |
| Optional: fix the "experimental setup" → Methods section mapping and recompute the section table | Phase 1 | About 20 test sentences; no finding changes |
| Optional: recrawl Hop-2 contexts for the April edges without a sentence | Phase 1 | Would raise the 43% coverage; costs another long crawl |
| Rewrite §3.1–3.4 as in section 10 | Paper | |
| Revoke the old Semantic Scholar API key (still public on GitHub) | Sanjana | |

## References to check before citing

- Cohan, Ammar, van Zuylen, Cady (2019). *Structural Scaffolds for Citation Intent Classification in Scientific Publications.* NAACL. (SciCite)
- Beltagy, Lo, Cohan (2019). *SciBERT: A Pretrained Language Model for Scientific Text.* EMNLP. (SciCite macro-F1 about 85.5 for SciBERT; check the exact number in their table.)
