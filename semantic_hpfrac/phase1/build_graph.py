"""
Build the Phase 1 graph from SciCite directly (all three official splits).

Changes from a_data_prep_scaled.py:
  - Labeled edges point citing -> cited (the April graph had them reversed).
  - One labeled edge per SciCite example, so a (citing, cited) pair with
    several citation sentences keeps every sentence and its own label/split.
  - Every edge carries its SciCite split; test labels are never trained on.
  - Section name kept for the per-section analysis (Review 1, point 3).
  - Author nodes for Hop-0/Hop-1 papers (the April graph had none).
    Hop-2 authors are left out because the April crawl did not collect them
    for the train split, so including them would differ by split.
  - Node text is title [SEP] abstract for every layer; the citation sentence
    is the edge feature only.

Inputs : SciCite jsonl, data/hop01_metadata_scaled.json + data/scicite_hetero_scaled.pt
         (April paper embeddings, reused by id), data/cleaned/cleaned/hop2_v2.csv,
         data/phase1/{papers_meta,hop2_new}.jsonl (from phase1/crawl.py)
Outputs: data/phase1/graph.pt, data/phase1/edges.parquet, data/phase1/papers.parquet

    python phase1/build_graph.py        (from semantic_hpfrac/)
"""

import json
import os

import pandas as pd
import torch
from torch_geometric.data import HeteroData
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P1 = os.path.join(ROOT, "data", "phase1")
INTENTS = {"background": 0, "method": 1, "result": 2}
SPLITS = {"train": 0, "dev": 1, "test": 2, "unlabeled": -1}
SCIBERT = "allenai/scibert_scivocab_uncased"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def norm_section(s):
    s = str(s or "").lower()
    for key, name in [("intro", "introduction"), ("related", "related_work"), ("background", "related_work"),
                      ("method", "methods"), ("material", "methods"), ("experiment", "results"),
                      ("result", "results"), ("discussion", "discussion"), ("conclusion", "discussion")]:
        if key in s:
            return name
    return "other"


def embed(texts, max_length, batch_size=32):
    """Frozen SciBERT [CLS] vectors, same recipe as a_data_prep_scaled.py."""
    tok = AutoTokenizer.from_pretrained(SCIBERT)
    model = AutoModel.from_pretrained(SCIBERT).to(DEVICE).eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = tok(texts[i:i + batch_size], padding=True, truncation=True,
                    max_length=max_length, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out.append(model(**batch).last_hidden_state[:, 0, :].float().cpu())
        if (i // batch_size) % 200 == 0:
            print(f"    {i}/{len(texts)}")
    return torch.cat(out) if out else torch.zeros(0, 768)


def node_text(title, abstract):
    title = title if isinstance(title, str) and title else "Unknown Title"
    abstract = abstract if isinstance(abstract, str) and abstract else title
    return f"{title} [SEP] {abstract}"


def main():
    # ---- SciCite labeled edges -------------------------------------------
    rows = []
    for split in ("train", "dev", "test"):
        for line in open(os.path.join(ROOT, "scicite_raw_data", "scicite", f"{split}.jsonl")):
            d = json.loads(line)
            rows.append({"citing_id": d["citingPaperId"], "cited_id": d["citedPaperId"], "hop": 1,
                         "split": split, "label": d["label"], "section": norm_section(d.get("sectionName")),
                         "text": d["string"]})
    labeled = pd.DataFrame(rows)

    # ---- Hop-2 edges: April crawl (train) + Phase 1 crawl (dev/test) ------
    old = pd.read_csv(os.path.join(ROOT, "data", "cleaned", "cleaned", "hop2_v2.csv"))
    hop2_old = pd.DataFrame({"citing_id": old["hop2_id"], "cited_id": old["hop1_id"], "text": old["citation_text"]})
    new = pd.DataFrame(read_jsonl(os.path.join(P1, "hop2_new.jsonl")))
    hop2_new = pd.DataFrame({"citing_id": new["hop2_id"], "cited_id": new["hop1_id"],
                             "text": new["contexts"].map(lambda c: c[0] if c else None)})
    hop2 = pd.concat([hop2_old, hop2_new]).drop_duplicates(["citing_id", "cited_id"])
    labeled_pairs = set(zip(labeled["citing_id"], labeled["cited_id"]))
    hop2 = hop2[[p not in labeled_pairs for p in zip(hop2["citing_id"], hop2["cited_id"])]]
    hop2 = hop2.assign(hop=2, split="unlabeled", label=None, section="other")
    hop2["has_context"] = hop2["text"].notna()
    hop2["text"] = hop2["text"].fillna("Citation context missing.")  # April placeholder, kept for consistency
    labeled["has_context"] = True
    edges = pd.concat([labeled, hop2], ignore_index=True)

    # ---- Papers: metadata and reusable April embeddings -------------------
    print("loading April metadata and embeddings...")
    old_meta = json.load(open(os.path.join(ROOT, "data", "hop01_metadata_scaled.json")))
    old_x = torch.load(os.path.join(ROOT, "data", "scicite_hetero_scaled.pt"), weights_only=False)["paper"].x
    old_row = {pid: i for i, pid in enumerate(old_meta)}

    meta = {pid: {"title": m["title"], "abstract": m["abstract"], "year": m["year"]} for pid, m in old_meta.items()}
    authors = {}
    for r in read_jsonl(os.path.join(P1, "papers_meta.jsonl")):
        if r["found"]:
            meta[r["paper_id"]] = {"title": r["title"], "abstract": r["abstract"], "year": r["year"]}
            authors[r["paper_id"]] = [a for a, _ in r["authors"] if a]
    for _, r in new.drop_duplicates("hop2_id").iterrows():
        meta.setdefault(r["hop2_id"], {"title": r["title"], "abstract": r["abstract"], "year": r["year"]})

    layer = {}
    for pid in edges.loc[edges["hop"] == 2, "citing_id"]:
        layer[pid] = 2
    for pid in labeled["citing_id"]:
        layer[pid] = 1
    for pid in labeled["cited_id"]:
        layer[pid] = 0
    paper_ids = sorted(layer)
    idx = {pid: i for i, pid in enumerate(paper_ids)}
    papers = pd.DataFrame({"paper_id": paper_ids, "layer": [layer[p] for p in paper_ids]})
    papers["year"] = [pd.to_numeric(meta.get(p, {}).get("year"), errors="coerce") for p in paper_ids]
    papers["has_meta"] = [p in meta for p in paper_ids]

    # Reuse an April embedding unless April only had placeholder text for the
    # paper (a_data_prep_scaled.py embedded "Unknown Title" for missing ones).
    reuse = [p in old_row and old_meta[p]["title"] != "Unknown Title" for p in paper_ids]
    x = torch.zeros(len(paper_ids), 768)
    reuse_rows = [i for i, r in enumerate(reuse) if r]
    x[reuse_rows] = old_x[[old_row[paper_ids[i]] for i in reuse_rows]]
    todo = [i for i, r in enumerate(reuse) if not r]
    print(f"papers: {len(paper_ids):,} ({len(reuse_rows):,} reused, {len(todo):,} to embed)")
    texts = [node_text(meta.get(paper_ids[i], {}).get("title"), meta.get(paper_ids[i], {}).get("abstract")) for i in todo]
    if todo:
        x[todo] = embed(texts, max_length=512)

    # ---- Edge features ----------------------------------------------------
    print(f"edges: {len(edges):,}; embedding citation contexts...")
    uniq = edges["text"].astype(str).drop_duplicates().tolist()
    pos = {t: i for i, t in enumerate(uniq)}
    edge_x = embed(uniq, max_length=128)[[pos[t] for t in edges["text"].astype(str)]]

    year = papers.set_index("paper_id")["year"]
    dt = edges["citing_id"].map(year) - edges["cited_id"].map(year)
    edges["delta_t_missing"] = dt.isna()
    edges["delta_t"] = dt.fillna(dt.groupby(edges["hop"]).transform("median")).clip(lower=0)

    # ---- Authors (Hop-0 and Hop-1 papers only) ----------------------------
    pa = [(a, p) for p in paper_ids if layer[p] < 2 for a in authors.get(p, [])]
    author_ids = sorted({a for a, _ in pa})
    aidx = {a: i for i, a in enumerate(author_ids)}
    writes = torch.tensor([[aidx[a] for a, _ in pa], [idx[p] for _, p in pa]], dtype=torch.long).reshape(2, -1)
    # author feature = mean embedding of the author's papers in the graph
    ax = torch.zeros(len(author_ids), 768).index_add_(0, writes[0], x[writes[1]])
    ax /= torch.bincount(writes[0], minlength=len(author_ids)).clamp(min=1).unsqueeze(1)

    data = HeteroData()
    data["paper"].x = x
    data["author"].x = ax
    e = data["paper", "cites", "paper"]
    e.edge_index = torch.tensor([edges["citing_id"].map(idx).to_numpy(), edges["cited_id"].map(idx).to_numpy()])
    e.edge_attr = edge_x
    e.delta_t = torch.tensor(edges["delta_t"].to_numpy(), dtype=torch.float).unsqueeze(1)
    e.y = torch.tensor(edges["label"].map(INTENTS).fillna(-1).astype(int).to_numpy())
    e.split = torch.tensor(edges["split"].map(SPLITS).to_numpy())
    e.hop = torch.tensor(edges["hop"].to_numpy())
    data["author", "writes", "paper"].edge_index = writes

    torch.save(data, os.path.join(P1, "graph.pt"))
    edges.drop(columns="text").to_parquet(os.path.join(P1, "edges.parquet"))
    papers.to_parquet(os.path.join(P1, "papers.parquet"))

    print(data)
    print(edges.groupby(["hop", "split"]).size())
    print(f"time gap missing: {edges.groupby('hop')['delta_t_missing'].mean().round(3).to_dict()}")
    print(f"authors: {len(author_ids):,} on {len({p for _, p in pa}):,} papers")


if __name__ == "__main__":
    main()
