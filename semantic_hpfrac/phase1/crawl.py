"""
Phase 1 crawl: fill in what the April crawl never fetched for SciCite dev/test.

1. Paper metadata + authors for every SciCite paper (citing and cited, all
   splits) via the Semantic Scholar batch endpoint. Authors were never
   collected for most of them, and dev/test papers have no metadata at all.
2. Hop-2 citers (with citation contexts) of every SciCite citing paper that
   has none in hop2_v2.csv, capped at 50 per paper like the April crawl.

Resumable: re-running skips work already saved under data/phase1/.
Needs S2_API_KEY in the environment.

    python phase1/crawl.py            (from semantic_hpfrac/)
"""

import json
import os
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCICITE = os.path.join(ROOT, "scicite_raw_data", "scicite")
OUT = os.path.join(ROOT, "data", "phase1")
PAPERS_OUT = os.path.join(OUT, "papers_meta.jsonl")
HOP2_OUT = os.path.join(OUT, "hop2_new.jsonl")
HOP2_DONE = os.path.join(OUT, "hop2_done.txt")
API = "https://api.semanticscholar.org/graph/v1"
HOP2_CAP = 50  # same cap as the April crawl (max 50 citers per Hop-1 paper in hop2_v2.csv)

KEY = os.environ.get("S2_API_KEY", "")
HEADERS = {"x-api-key": KEY} if KEY else {}


def request(method, url, tries=12, **kw):
    wait, attempt = 2, 0
    while attempt < tries:
        try:
            r = requests.request(method, url, headers=HEADERS, timeout=60, **kw)
        except requests.RequestException as e:
            # Network outages don't count against `tries`: wait them out.
            print(f"  connection error ({type(e).__name__}); retry in {wait}s")
            time.sleep(wait); wait = min(wait * 2, 120)
            continue
        if r.status_code == 429:
            # Rate limits are not failures: keep waiting, up to 5 min apart.
            print(f"  HTTP 429; retry in {wait}s")
            time.sleep(wait); wait = min(wait * 2, 300)
            continue
        attempt += 1
        if r.status_code == 200:
            time.sleep(1.05)  # keyed limit is 1 request/second
            return r.json()
        if r.status_code == 404:
            return None
        print(f"  HTTP {r.status_code}; retry in {wait}s")
        time.sleep(wait); wait = min(wait * 2, 120)
    raise RuntimeError(f"giving up on {url}")


def load_scicite():
    rows = []
    for split in ("train", "dev", "test"):
        with open(os.path.join(SCICITE, f"{split}.jsonl")) as f:
            rows += [json.loads(line) for line in f]
    return pd.DataFrame(rows)


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def crawl_metadata(paper_ids):
    done = {r["paper_id"] for r in read_jsonl(PAPERS_OUT)}
    todo = sorted(set(paper_ids) - done)
    print(f"[meta] {len(done)} saved, {len(todo)} to fetch")
    fields = "title,abstract,year,authors"
    with open(PAPERS_OUT, "a") as out:
        # Small batches: the batch endpoint rate-limits large requests much
        # harder than single-paper calls. Wait out 429s instead of giving up.
        for i in range(0, len(todo), 100):
            chunk = todo[i:i + 100]
            res = request("POST", f"{API}/paper/batch", tries=60, params={"fields": fields}, json={"ids": chunk})
            for pid, p in zip(chunk, res or [None] * len(chunk)):
                rec = {"paper_id": pid, "found": p is not None}
                if p:
                    rec.update(title=p.get("title"), abstract=p.get("abstract"), year=p.get("year"),
                               authors=[(a.get("authorId"), a.get("name")) for a in p.get("authors") or []])
                out.write(json.dumps(rec) + "\n")
            out.flush()
            if (i // 100) % 10 == 9 or i + 100 >= len(todo):
                print(f"[meta] {min(i + 100, len(todo))}/{len(todo)}")


def crawl_hop2(citing_ids):
    done = set(open(HOP2_DONE).read().split()) if os.path.exists(HOP2_DONE) else set()
    todo = sorted(set(citing_ids) - done)
    print(f"[hop2] {len(done)} done, {len(todo)} to fetch")
    fields = "contexts,intents,title,abstract,year,authors"
    with open(HOP2_OUT, "a") as out, open(HOP2_DONE, "a") as log:
        for n, pid in enumerate(todo, 1):
            try:
                res = request("GET", f"{API}/paper/{pid}/citations",
                              params={"fields": fields, "limit": HOP2_CAP})
            except RuntimeError as e:
                print(f"  skipped {pid}: {e}")  # not marked done, so a rerun retries it
                continue
            for c in (res or {}).get("data", []):
                p = c.get("citingPaper") or {}
                if not p.get("paperId"):
                    continue
                out.write(json.dumps({
                    "hop1_id": pid, "hop2_id": p["paperId"], "title": p.get("title"),
                    "abstract": p.get("abstract"), "year": p.get("year"),
                    "authors": [(a.get("authorId"), a.get("name")) for a in p.get("authors") or []],
                    "contexts": c.get("contexts") or [], "s2_intents": c.get("intents") or [],
                }) + "\n")
            log.write(pid + "\n")
            out.flush(); log.flush()
            if n % 100 == 0:
                print(f"[hop2] {n}/{len(todo)}")


def main():
    if not KEY:
        raise SystemExit("Set S2_API_KEY first.")
    os.makedirs(OUT, exist_ok=True)
    sc = load_scicite()
    # Hop-2 first: it uses the single-paper endpoint, which stays usable when
    # the batch endpoint is rate-limited.
    have_hop2 = set(pd.read_csv(os.path.join(ROOT, "data", "cleaned", "cleaned", "hop2_v2.csv"),
                                usecols=["hop1_id"])["hop1_id"])
    crawl_hop2(set(sc["citingPaperId"]) - have_hop2)
    crawl_metadata(set(sc["citingPaperId"]) | set(sc["citedPaperId"]))
    print("done")


if __name__ == "__main__":
    main()
