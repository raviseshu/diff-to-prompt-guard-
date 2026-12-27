# 🧠 Adaptive-KV

**A budget-aware, tiered KV-cache engine for long-context LLM sessions on 8 GB, CPU-only laptops — no OOM crashes, no heavy OS swapping.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![Backend](https://img.shields.io/badge/backend-llama.cpp%20%2F%20llama--cpp--python-informational)](https://github.com/ggerganov/llama.cpp)
[![License](https://img.shields.io/badge/license-MIT-green)](#-license)

> ✅ **Status:** the reference implementation is in place — budget monitor, tiered block manager, Q4_0 compressor, disk-backed cold pool and the llama.cpp runner — covered by a 37-test suite, with both eviction benchmarks runnable out of the box. The roadmap items below are still open.

## 🔥 The Problem

Model weights are static, but the KV (Key-Value) cache grows linearly with every token. Most local setups rely on a hard `-c 2048` cutoff — so you either crash when you exceed RAM, or fall back to a naive FIFO sliding window that forgets your system prompt and early context.

Adaptive-KV treats KV memory like a real operating-system cache: keep active tokens **hot**, compress **warm** blocks, and demote/rehydrate **cold** blocks on demand.

## 🎯 How Tiered KV-Cache Management Works

| Tier | Storage | Precision | Purpose |
| --- | --- | --- | --- |
| **Tier 0 — Hot (Pinned)** | Active RAM | FP16 / Q8_0 | System prompt (attention sinks) + most recent token window |
| **Tier 1 — Warm** | Active RAM (compressed) | Q4_0 / Int4 | Mid-session history compressed to cut memory by 2–4× |
| **Tier 2 — Cold** | Disk / mmap swap pool | Quantized binary blocks | Older evicted context blocks, rehydrated only if queried again |

Three properties make the difference over a plain sliding window:

- **Attention sinks stay pinned.** The opening system prompt is never evicted, so the model keeps its role and instructions for the whole session.
- **Compression before eviction.** Warm history is re-quantized to Q4_0/Int4 rather than dropped, trading a little precision for 2–4× the context.
- **Disk is the last resort, not the first.** Cold blocks spill to a memory-mapped pool and are paged back in only when a query actually touches them.

## 🏗️ Architecture

```text
Incoming Token Stream (Prompt + Generation)
                    │
                    ▼
┌──────────────────────────────────────────────────────────┐
│            Budget Monitor (psutil RSS Watcher)           │
│   • Soft limit: 70% of RAM budget → Trigger compression  │
│   • Hard limit: 85% of RAM budget → Evict / demote cold  │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│                 Tiered Block Manager                     │
│  [Tier 0: Hot Pinned]  [Tier 1: Q4 Warm]  [Tier 2: Disk] │
│   • Attention sinks     • 2–4× smaller     • Lazy reload │
│   • Recent sliding win  • Low perplexity   • Zero OOM    │
└───────────────────────────┬──────────────────────────────┘
                            ▼
┌──────────────────────────────────────────────────────────┐
│          Local Inference Backend (llama.cpp CPU)         │
│   • Supports Qwen2.5-0.5B / Llama-3.2-1B / Qwen3.5-4B    │
│   • Standardized metrics: Peak RSS, TTFT, Recall @ 4k+   │
└──────────────────────────────────────────────────────────┘
```

## 📂 Project Structure

```text
adaptive-kv/
├── README.md
├── requirements.txt
├── configs/
│   └── cache_budget.yaml          # Soft/hard RAM thresholds, sink size, tier policies
├── src/
│   ├── monitor.py                 # Real-time RSS memory & budget watcher
│   ├── block_manager.py           # Hot / Warm / Cold KV block lifecycle & eviction
│   ├── compressor.py              # Block quantization helpers (FP16 -> Q8_0 / Q4_0)
│   ├── rehydrator.py              # On-demand reload of evicted cold blocks from disk
│   └── runner.py                  # Wrapper around llama.cpp server / llama-cpp-python
├── evals/
│   ├── multi_turn_session.py       # Multi-turn replay with per-turn recall/rehydration trace
│   ├── long_context_recall.py      # Needle-in-a-haystack test across 2k–8k tokens
│   ├── benchmark_eviction.py       # FIFO vs. Attention-Sink vs. Adaptive-KV comparison
│   └── turns_example.json          # Example multi-turn conversation with expectations
└── tests/
    ├── test_block_manager.py      # Unit tests for eviction and pinning logic
    └── test_multi_turn_session.py # Harness parsing, accounting and CLI
```

## ⚡ Quick Start

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/raviseshu/adaptive-kv.git
cd adaptive-kv

python -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows PowerShell

pip install -r requirements.txt
```

### 2. Configure Your RAM Budget

Edit `configs/cache_budget.yaml` to match your laptop's available memory:

```yaml
budget:
  max_ram_mb: 2400          # Hard cap for model + KV cache on an 8 GB machine
  soft_threshold_pct: 70    # Begin compressing warm blocks to Q4_0
  hard_threshold_pct: 85    # Demote lowest-priority cold blocks to disk

tiers:
  pinned_sink_tokens: 128   # Always keep the opening system prompt in Tier 0
  recent_window_tokens: 512 # Active sliding window kept hot
  cold_store_dir: "./.kv_pool"
```

### 3. Run the Long-Context Eviction Benchmark

Compare naive FIFO, attention-sink only, and Adaptive-KV across a 4,096-token session:

```bash
python evals/benchmark_eviction.py \
  --config configs/cache_budget.yaml \
  --context-length 4096 \
  --policy all
```

### ### 4. Run a Multi-Turn Session

`evals/multi_turn_session.py` replays a conversation through the engine, registering each prompt and completion as it arrives, so a later turn can recall something from turn 1. Turns come from a JSON list (or a text file with one prompt per line), optionally with `expect` substrings that the answer must contain — handy for checking that earlier context survived compression or disk rehydration:

```bash
python evals/multi_turn_session.py --turns-file evals/turns_example.json
python evals/multi_turn_session.py --turns-file evals/turns_example.json --recent-window 128
python evals/multi_turn_session.py --turns-file turns.json \
  --backend llama-cpp --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf --out session.json
```

```
Adaptive-KV multi-turn session
  turns            : 4
  tokens           : 99 prompt / 140 completion
  peak RSS         : 36.2 MB (KV in RAM 119.5 MB, on disk 0.0 MB)
  engine work      : 0 compressions, 0 demotions, 0 rehydrations, 0 dropped, 0 unrelieved steps
  blocks           : 1 tracked, 239 tokens retained

 #  prompt tok  comp tok  rehydr    kv RAM   ttft ms  answer
------------------------------------------------------------
 1          34        35       0      34.5         -  [mock backend] received a 34-token prompt and was asked for ...
```

With `--backend llama-cpp` the per-turn `rehydr` column shows how many times a block was paged back in from the cold pool, and `--out session.json` writes the full trace (per-turn tokens, TTFT, KV totals, engine counters) plus `totals`.

With a small `--kv-bytes-per-token` (e.g. `--kv-bytes-per-token 2000000 --recent-window 128 --block-tokens 128`) the mock backend is enough to watch the engine behave: KV grows turn by turn, and the engine reports compressions, demotions and rehydrations without needing a model.

### 5. Sample Output Summary

| Policy | Peak RSS (RAM) | System prompt retained? | Cold recall score | OOM / swap? |
| --- | --- | --- | --- | --- |
| No eviction (FP16) | ~3.8 GB | ✅ Yes | High | ❌ Yes — swaps heavily |
| Naive FIFO (`-c 2048`) | ~1.6 GB | ❌ No — forgotten | Low | ✅ No |
| **Adaptive-KV (tiered)** | **~1.5 GB** | ✅ Yes — pinned | High — rehydrated | ✅ No |

> Results are illustrative for a 4,096-token session on an 8 GB / 4-core CPU laptop. Reproduce them with the benchmark command above on your own hardware.

## 🗺️ Roadmap

- [x] Real-time RSS budget watcher with soft/hard eviction triggers
- [x] Attention-sink pinning for system prompt retention
- [x] Disk-backed cold block pool for zero-OOM sessions
- [ ] Async background prefetching for cold block rehydration
- [ ] Integration plugin for local manuscript/chat UIs (React + FastAPI)
- [ ] Support for multi-turn character card state snapshots

## 📄 License

MIT License — free to use, modify, and integrate into your local-first AI tools.
