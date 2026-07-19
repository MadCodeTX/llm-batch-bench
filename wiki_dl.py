#!/usr/bin/env python3
"""Incremental Wikipedia downloader v2: Featured/Good articles, text + images, target 10GB.

Seeds a title queue from Category:Featured_articles and Category:Good_articles
(long, image-rich, near-zero rejection), falls back to length-filtered random pages
if categories exhaust. Resumable via state.json. 16 workers; images come from the
CDN (upload.wikimedia.org), API calls stay modest.
"""
import json
import os
import queue
import threading
import time
import urllib.parse
import urllib.request

OUT = "/workspace/wiki"
TARGET_BYTES = 10 * 1024**3
UA = {"User-Agent": "nick-llm-bench/1.0 (your-email@example.com)"}
API = "https://en.wikipedia.org/w/api.php"

os.makedirs(f"{OUT}/images", exist_ok=True)
lock = threading.Lock()
state = {"bytes": 0, "articles": 0, "seen": []}
statefile = f"{OUT}/state.json"
if os.path.exists(statefile):
    state.update(json.load(open(statefile)))
seen = set(state.get("seen") or [])
state["seen"] = []  # keep state.json small; dedupe within-run + by file presence
titles_q = queue.Queue(maxsize=5000)


def get(url, binary=False, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=45) as r:
                d = r.read()
                time.sleep(0.25)  # pacing: stay well under Wikimedia rate limits
                return d if binary else json.loads(d)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(30 + 15 * i)
                continue
            if i == tries - 1:
                raise
            time.sleep(1 + i)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(1 + i)


def feeder():
    for cat in ("Category:Featured_articles", "Category:Good_articles"):
        cont = None
        while True:
            params = {"action": "query", "list": "categorymembers", "cmtitle": cat,
                      "cmnamespace": 0, "cmlimit": 500, "format": "json"}
            if cont:
                params["cmcontinue"] = cont
            try:
                d = get(f"{API}?{urllib.parse.urlencode(params)}")
            except Exception:
                time.sleep(5)
                continue
            for m in d.get("query", {}).get("categorymembers", []):
                titles_q.put((m["pageid"], m["title"]))
            cont = d.get("continue", {}).get("cmcontinue")
            if not cont:
                break
    # fallback: length-filtered random pages forever
    while True:
        params = {"action": "query", "generator": "random", "grnnamespace": 0,
                  "grnlimit": 50, "prop": "info", "format": "json"}
        try:
            d = get(f"{API}?{urllib.parse.urlencode(params)}")
            for p in d.get("query", {}).get("pages", {}).values():
                if p.get("length", 0) > 15000:
                    titles_q.put((p["pageid"], p["title"]))
        except Exception:
            time.sleep(5)


def full_text(pageid):
    q = urllib.parse.urlencode({"action": "query", "prop": "extracts", "explaintext": 1,
                                "format": "json", "pageids": pageid})
    d = get(f"{API}?{q}")
    return d["query"]["pages"][str(pageid)].get("extract", "")


def media(title):
    t = urllib.parse.quote(title.replace(" ", "_"), safe="")
    try:
        d = get(f"https://en.wikipedia.org/api/rest_v1/page/media-list/{t}")
    except Exception:
        return []
    out = []
    for item in d.get("items", []):
        if item.get("type") != "image":
            continue
        srcset = item.get("srcset") or []
        if not srcset:
            continue
        src = srcset[0].get("src", "")
        if src.startswith("//"):
            src = "https:" + src
        low = src.lower()
        if not (".jpg" in low or ".jpeg" in low or ".png" in low):
            continue
        out.append(src)
        if len(out) >= 4:
            break
    return out


def worker():
    while True:
        with lock:
            if state["bytes"] >= TARGET_BYTES:
                return
        try:
            pageid, title = titles_q.get(timeout=30)
        except queue.Empty:
            continue
        with lock:
            if pageid in seen:
                continue
            seen.add(pageid)
        if os.path.exists(f"{OUT}/images/{pageid}_0.jpg") or \
           os.path.exists(f"{OUT}/images/{pageid}_0.png"):
            continue
        try:
            text = full_text(pageid)
            if len(text) < 4000:
                continue
            paths, nbytes = [], 0
            for i, u in enumerate(media(title)):
                try:
                    d = get(u, binary=True)
                except Exception:
                    continue
                if len(d) < 5000:
                    continue
                ext = "png" if ".png" in u.lower() else "jpg"
                p = f"images/{pageid}_{i}.{ext}"
                open(f"{OUT}/{p}", "wb").write(d)
                paths.append(p)
                nbytes += len(d)
            if not paths:
                continue
            rec = {"pageid": pageid, "title": title, "text": text[:40000], "images": paths}
            line = json.dumps(rec, ensure_ascii=False)
            with lock:
                shard = state["articles"] // 1000
                with open(f"{OUT}/articles-{shard:03d}.jsonl", "a") as f:
                    f.write(line + "\n")
                state["articles"] += 1
                state["bytes"] += len(line.encode()) + nbytes
                a, b = state["articles"], state["bytes"]
                json.dump({"bytes": state["bytes"], "articles": state["articles"]},
                          open(statefile, "w"))
            if a % 200 == 0:
                print(f"{time.strftime('%H:%M:%S')} articles={a} bytes={b/1e9:.2f}GB", flush=True)
        except Exception as e:
            print("ERR", title, repr(e)[:100], flush=True)


threading.Thread(target=feeder, daemon=True).start()
threads = [threading.Thread(target=worker, daemon=True) for _ in range(5)]
for t in threads:
    t.start()
for t in threads:
    t.join()
print("DONE", {"bytes": state["bytes"], "articles": state["articles"]}, flush=True)
