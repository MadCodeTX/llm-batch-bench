# Batch VLM inference: NVFP4 vs FP8 vs BF16 on real Wikipedia work
### Qwen3.6-27B & Gemma-4-31B on a $1.89/hr RTX PRO 6000 Blackwell — vs a 2×4090 home server

I wanted real numbers for a question that benchmark suites don't answer: **what does quantization
actually buy you on a batch vision workload** — not synthetic decode loops, but "here are 2,475
Wikipedia articles with their images, summarize them and extract concepts."

Everything here was run on rented RunPod GPUs (~$15 total including mistakes, ~$5 if you rerun it
clean with the included scripts) plus a home dual-4090 box for comparison.

## Method

- **Corpus**: 2,475 Wikipedia Featured/Good articles (full text, avg ~3.1K prompt tokens) each
  with up to 2 real article images. Built with `wiki_dl.py` (polite API crawler) — plus
  `wit_join.py`, a trick worth stealing: join the WIT image dataset against the wikipedia dump
  by page title on HF infrastructure and you get a full-text+images corpus at >1 GB/s instead
  of crawling.
- **Tasks**: alternate per article — ~200-word summary | JSON concept extraction. Both
  multimodal (images attached as base64). `max_tokens=350`, temp 0.3.
- **Driver**: `bench_driver.py` — 24 concurrent streams, 12-minute steady state, frozen article
  sequence (every config sees identical inputs in identical order). Zero failed requests in all
  completed runs.
- **Serving**: `vllm/vllm-openai:latest` (July 2026), `--max-model-len 16384`, defaults otherwise.
  Qwen ran thinking-off, Gemma ran its native thinking mode — so compare **within** a model
  family, not across.
- **Hardware**: single RTX PRO 6000 Blackwell Workstation 96GB (RunPod Secure, $1.89/hr), one
  fresh pod per config. Full pod lifecycle automated in `run_config.sh`.

## Results — RTX PRO 6000 (96GB, Blackwell)

| config | HF repo | articles/hr | prompt tok/s | out tok/s | p50 lat | $/1K articles |
|---|---|---|---|---|---|---|
| Qwen3.6-27B NVFP4 | `nvidia/Qwen3.6-27B-NVFP4` | **4,228** | 3,683 | 382 | 21.5s | **$0.45** |
| Qwen3.6-27B FP8 | `Qwen/Qwen3.6-27B-FP8` | 4,206 | 3,662 | 370 | 20.3s | $0.45 |
| Gemma-4-31B NVFP4 | `nvidia/Gemma-4-31B-IT-NVFP4` | 3,831 | 3,403 | 323 | 22.3s | $0.49 |
| Gemma-4-31B FP8 | `RedHatAI/gemma-4-31B-it-FP8-block` | 3,022 | 2,682 | 255 | 27.7s | $0.63 |
| Gemma-4-31B BF16 | `google/gemma-4-31B-it` | 2,223 | 1,965 | 188 | 37.3s | $0.85 |
| Qwen3.6-27B BF16 | `Qwen/Qwen3.6-27B` | *failed to boot, 2 attempts* | — | — | — | — |

**Takeaways:**
- On Qwen, NVFP4 ≈ FP8 (within noise). Pick by VRAM.
- On Gemma the ladder is stark: **NVFP4 is 1.27× FP8 and 1.72× BF16**. Full precision nearly
  doubles your cost per article. The native FP4 kernels on Blackwell are clearly doing work here —
  gemma's FP8-block checkpoint seems to hit a slower path on SM120.
- Practical number: **~$0.45–0.50 per 1,000 illustrated wiki articles** (summary or concept
  extraction) at ~4.2K articles/hour on a single mid-tier card.
- Output quality (spot-checked samples in `results/`): coherent and on-task across all quants.

## Home server comparison — 2×RTX 4090 (48GB, TP=2, Ada/Marlin)

Same driver, same frozen corpus, same request mix. vLLM with per-model tuned configs
(`VLLM_TEST_FORCE_FP8_MARLIN=1`, FP8 KV cache).

| config | articles/hr | prompt tok/s | out tok/s | p50 lat | vs rented Blackwell |
|---|---|---|---|---|---|
| Qwen3.6-27B NVFP4 (Marlin W4A16) | **2,353** | 2,028 | 211 | 38.7s | 56% |
| Qwen3.6-27B FP8 (Marlin) | 1,688 | 1,443 | 148 | 51.3s | 40% |
| Gemma-4-31B QAT w4a16 | 1,614 | 1,418 | 157 | 53.9s | 42% |

**Takeaways:**
- **4-bit wins even harder on Ada than on Blackwell**: NVFP4-via-Marlin beats FP8-via-Marlin
  by 39% on the same 4090s (bandwidth-bound — half the weight traffic).
- The home box sustains **40–56% of the $1.89/hr Blackwell card's throughput**. At ~0.7 kW
  system draw and $0.15/kWh, that's roughly **$0.04–0.06 per 1,000 articles in marginal
  electricity** — an order of magnitude below the ~$0.45–0.50 rented — if you already own
  the hardware and don't count your capex.
- Zero request failures on either platform across all 8 completed configs.

## Bonus: raw throughput sweep, Qwen3.6-35B-A3B-FP8 (MoE, 3B active)

Separate text-only benchmark from the night before (384-tok generations, 3N requests at
concurrency N):

| metric | 2×4090 (home) | H100 SXM $2.99/hr | B200 $5.89/hr |
|---|---|---|---|
| single-stream decode | ~157 tok/s | 222 | 238 |
| prefill 18K-tok prompt | — | 1,630 tok/s | **21,246 tok/s** |
| aggregate @64 streams | — | 1,869 tok/s | **6,484 tok/s** |
| $/M output tok @64 | — | $0.44 | $0.26 |

The B200's prefill is absurd. For long-context batch work the frontier card is also the
*cheaper* card per token.

## Gotchas we hit (so you don't)

1. **runpodctl 2.7.2 `--terminate-after`/`--stop-after` silently never fire.** A crashlooping
   pod burned $4.90 before we noticed. Don't trust them — script your own lifecycle with a
   trap (see `run_config.sh`).
2. **`Qwen/Qwen3.6-27B` (BF16) would not boot** on `vllm/vllm-openai:latest` — two attempts,
   while the *bigger* gemma BF16 booted in 40s on the same flow. No pod logs via CLI to
   diagnose. The FP8/NVFP4 qwen repos boot fine. Anyone else seen this?
3. vLLM's **defaults accepted 2 images/prompt** for both model families — the
   `--limit-mm-per-prompt` flag (whose JSON gets mangled by RunPod's dockerArgs parsing,
   causing an instant crashloop) was never needed.
4. NVFP4 checkpoints run great on **workstation Blackwell (SM120)** in current vLLM — no
   special flags.
5. HF anonymous rate limits will randomly fail a 6-model prefetch; retries with
   `HF_HUB_DISABLE_XET=1` fixed it on a 4GB-RAM pod (xet is RAM-hungry).

## Repro

```
# corpus (adjust target size in wiki_dl.py / wit_join.py)
python3 wiki_dl.py                     # polite crawler -> wiki/
python3 wit_join.py                    # bulk WIT+dump join (needs the HF datasets)

# one full benchmark config on RunPod (creates pod, benches, terminates)
./run_config.sh qwen-nvfp4 nvidia/Qwen3.6-27B-NVFP4

# or against any OpenAI-compatible endpoint
WIKI_DIR=./wiki RESULTS_DIR=. python3 bench_driver.py \
  --base http://localhost:8000 --label mytest --minutes 12 --concurrency 24
```

Raw per-run JSON (including sample outputs) in `results/`.
