#!/usr/bin/env python3
"""Vision batch-benchmark driver: Wikipedia summarization + concept extraction.

Runs on the CPU orchestrator against a vLLM endpoint. Articles are processed in
stable download order (fair cross-config comparison: every config sees the same
sequence). Article i -> summarize if i even, concept-extract if odd; each article
is used once per run (no prefix-cache distortion).

Usage: bench_driver.py --base URL --label NAME [--minutes 12] [--concurrency 24]
                       [--no-thinking-kwarg]
"""
import argparse
import base64
import concurrent.futures
import glob
import json
import os
import threading
import time
import urllib.request

WIKI = os.environ.get("WIKI_DIR", "/workspace/wiki")
KEY = os.environ.get("VLLM_API_KEY", "none")
RESULTS_DIR = os.environ.get("RESULTS_DIR", "/workspace")

SUMMARIZE = ("Summarize this Wikipedia article in about 200 words. Consider both the "
             "article text and the attached image(s); mention what the images show "
             "where relevant.")
EXTRACT = ('Extract the key concepts from this Wikipedia article (text and attached '
           'image(s)) as JSON: {"concepts": [{"name": str, "type": str, '
           '"description": str}]} with 5-15 concepts. Return ONLY the JSON.')


def load_articles():
    # manifest.jsonl is a frozen snapshot: all configs benchmark the same sequence
    if os.path.exists(f"{WIKI}/manifest.jsonl"):
        shards = [f"{WIKI}/manifest.jsonl"]
    else:
        shards = sorted(glob.glob(f"{WIKI}/articles-*.jsonl"))
    arts = []
    for shard in shards:
        with open(shard) as f:
            for line in f:
                try:
                    arts.append(json.loads(line))
                except Exception:
                    pass
    return arts


def to_data_url(path):
    ext = "png" if path.endswith("png") else "jpeg"
    with open(f"{WIKI}/{path}", "rb") as f:
        return f"data:image/{ext};base64," + base64.b64encode(f.read()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--minutes", type=float, default=12)
    ap.add_argument("--concurrency", type=int, default=24)
    ap.add_argument("--no-thinking-kwarg", action="store_true")
    args = ap.parse_args()

    model = json.load(urllib.request.urlopen(urllib.request.Request(
        args.base + "/v1/models", headers={"Authorization": f"Bearer {KEY}",
                                           "User-Agent": "curl/8"}), timeout=60))["data"][0]["id"]
    arts = load_articles()
    print(f"[{args.label}] model={model} articles_available={len(arts)}", flush=True)

    deadline = time.time() + args.minutes * 60
    lock = threading.Lock()
    stats = {"done": 0, "errors": 0, "prompt_tok": 0, "out_tok": 0, "lat": [],
             "img_count": 0}
    samples = []
    idx = {"i": 0}

    def next_article():
        with lock:
            if idx["i"] >= len(arts):
                return None, None
            i = idx["i"]
            idx["i"] += 1
        return i, arts[i]

    def one():
        i, art = next_article()
        if art is None:
            return False
        task = SUMMARIZE if i % 2 == 0 else EXTRACT
        content = [{"type": "text",
                    "text": f"Article: {art['title']}\n\n{art['text'][:12000]}\n\n{task}"}]
        nimg = 0
        for p in art["images"][:2]:
            try:
                if os.path.getsize(f"{WIKI}/{p}") > 3_000_000:
                    continue
                content.append({"type": "image_url", "image_url": {"url": to_data_url(p)}})
                nimg += 1
            except Exception:
                pass
        payload = {"model": model,
                   "messages": [{"role": "user", "content": content}],
                   "max_tokens": 350, "temperature": 0.3}
        if not args.no_thinking_kwarg:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        t0 = time.time()
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(
                args.base + "/v1/chat/completions",
                headers={"Authorization": f"Bearer {KEY}",
                         "Content-Type": "application/json", "User-Agent": "curl/8"},
                data=json.dumps(payload).encode()), timeout=300))
            dt = time.time() - t0
            u = r["usage"]
            msg = r["choices"][0]["message"]
            with lock:
                stats["done"] += 1
                stats["t_last"] = time.time()
                stats["prompt_tok"] += u["prompt_tokens"]
                stats["out_tok"] += u["completion_tokens"]
                stats["lat"].append(dt)
                stats["img_count"] += nimg
                if len(samples) < 6:
                    samples.append({"title": art["title"], "task": "sum" if i % 2 == 0
                                    else "ext", "nimg": nimg,
                                    "out": (msg.get("content") or "")[:500]})
        except Exception as e:
            with lock:
                stats["errors"] += 1
                if stats["errors"] <= 3:
                    print(f"[{args.label}] ERR {repr(e)[:150]}", flush=True)
        return True

    def worker():
        while time.time() < deadline:
            if not one():
                break

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(args.concurrency) as ex:
        for _ in range(args.concurrency):
            ex.submit(worker)
    wall = time.time() - t0
    if idx["i"] >= len(arts) and stats.get("t_last"):
        wall = max(stats["t_last"] - t0, 1.0)
        print(f"[{args.label}] NOTE: article pool exhausted; wall clipped to {wall:.0f}s",
              flush=True)

    lat = sorted(stats["lat"])
    out = {
        "label": args.label, "model": model, "wall_s": round(wall, 1),
        "requests_done": stats["done"], "errors": stats["errors"],
        "articles_per_hr": round(stats["done"] / wall * 3600),
        "prompt_tok_s": round(stats["prompt_tok"] / wall),
        "output_tok_s": round(stats["out_tok"] / wall),
        "avg_imgs_per_req": round(stats["img_count"] / max(stats["done"], 1), 2),
        "avg_prompt_tok": round(stats["prompt_tok"] / max(stats["done"], 1)),
        "avg_out_tok": round(stats["out_tok"] / max(stats["done"], 1)),
        "lat_p50_s": round(lat[len(lat) // 2], 1) if lat else None,
        "lat_p95_s": round(lat[int(len(lat) * 0.95)], 1) if lat else None,
        "samples": samples,
    }
    with open(f"{RESULTS_DIR}/results-{args.label}.json", "w") as f:
        json.dump(out, f, indent=2)
    brief = {k: v for k, v in out.items() if k != "samples"}
    print(f"[{args.label}] RESULT {json.dumps(brief)}", flush=True)


if __name__ == "__main__":
    main()
