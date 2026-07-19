#!/usr/bin/env python3
"""Bulk corpus builder: join WIT images with full-text wikipedia dump by page title.

1. Stream downloaded WIT parquet shards (English rows): save image bytes to
   /workspace/wiki/images/wit_*, build title -> image-paths index.
2. Stream wikipedia 20231101.en parquet shards: for titles in the index with
   text >= 4000 chars, emit article JSONL (full text + WIT images).
Shard files are named articles-1xx.jsonl so they sort after the crawler's.
"""
import glob
import json
import os
import sys

import pyarrow.parquet as pq

WIKI = "/workspace/wiki"
DS = "/workspace/hf-ds"
os.makedirs(f"{WIKI}/images", exist_ok=True)

# Pass 1: WIT shards -> images + title index
index = {}
img_bytes_total = 0
n_img = 0
for shard in sorted(glob.glob(f"{DS}/wit/data/*.parquet")):
    pf = pq.ParquetFile(shard)
    cols = ["image", "wit_features"]
    for batch in pf.iter_batches(batch_size=64, columns=cols):
        rows = batch.to_pylist()
        for r in rows:
            feats = r.get("wit_features") or []
            if isinstance(feats, dict):
                pairs = list(zip(feats.get("language") or [],
                                 feats.get("page_title") or []))
            else:
                pairs = [(f.get("language"), f.get("page_title")) for f in feats]
            title = next((t for lg, t in pairs if lg == "en" and t), None)
            if not title:
                continue
            img = (r.get("image") or {}).get("bytes")
            if not img or len(img) < 8000 or len(img) > 2_000_000:
                continue
            paths = index.setdefault(title, [])
            if len(paths) >= 4:
                continue
            p = f"images/wit_{n_img}.jpg"
            with open(f"{WIKI}/{p}", "wb") as f:
                f.write(img)
            paths.append(p)
            n_img += 1
            img_bytes_total += len(img)
    print(f"WIT shard done: {shard.split('/')[-1]} titles={len(index)} "
          f"imgs={n_img} ({img_bytes_total/1e9:.2f}GB)", flush=True)
    if img_bytes_total > 7e9:
        print("image cap reached, stopping pass 1", flush=True)
        break

print(f"PASS1 DONE titles={len(index)}", flush=True)

# Pass 2: wikipedia dump -> articles for indexed titles
shard_no = 100
count = 0
text_bytes = 0
out = open(f"{WIKI}/articles-{shard_no:03d}.jsonl", "a")
for shard in sorted(glob.glob(f"{DS}/wiki/20231101.en/*.parquet")):
    pf = pq.ParquetFile(shard)
    for batch in pf.iter_batches(batch_size=256, columns=["id", "title", "text"]):
        for r in batch.to_pylist():
            paths = index.get(r["title"])
            if not paths:
                continue
            text = r["text"] or ""
            if len(text) < 4000:
                continue
            rec = {"pageid": f"wit_{r['id']}", "title": r["title"],
                   "text": text[:40000], "images": paths}
            line = json.dumps(rec, ensure_ascii=False)
            out.write(line + "\n")
            count += 1
            text_bytes += len(line.encode())
            index.pop(r["title"])
            if count % 1000 == 0:
                out.close()
                shard_no += 1
                out = open(f"{WIKI}/articles-{shard_no:03d}.jsonl", "a")
                print(f"JOIN progress articles={count} text={text_bytes/1e9:.2f}GB",
                      flush=True)
out.close()
print(f"JOIN DONE articles={count} text_bytes={text_bytes/1e9:.2f}GB "
      f"img_bytes={img_bytes_total/1e9:.2f}GB", flush=True)
