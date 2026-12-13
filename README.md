# MidCue — Anticipatory Commerce Agent (Techfest IIT Bombay — AgentX PS1)

An incremental shopping agent combining a fast Python stdlib streaming Tier-1 rule gate (`0.07 ms/word`) with a lazy offline Tier-2 `all-MiniLM-L6-v2` ONNX semantic fallback in `finish()`.

## Quick Start

```bash
# Score the starter baseline on dev.jsonl
python evaluate.py

# Score MidCue and save per-request logs
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl

# Run unit tests
python -m unittest test_agent.py -v

# Start the interactive streaming & offline Whisper voice demo
python demo_server.py
```

## Architecture

- **`nlu.py` (`StreamingNLU`, `ParseState`):** Incremental parser supporting longest-phrase matching, glued tokens (`uk9`, `under2k`, `2500/-`), English/Hinglish/Devanagari words and numbers (`"forty five hundred"`, `"saadhe teen hazaar"`, `"काला कुर्ता"`), size-vs-budget lookahead, `twist_done` / `in_tail` tracking, and correction/pause guards.
- **`agent.py` (`Agent`):** Reads only schema vocabularies (`brand`, `category`, `colour`, and sized categories) from `catalogue.csv` in `__init__`. Runtime lookups go through counted `tools.search` (`k=100` complete-shelf caching, rule-gated commits on `in_tail`/`twist_done`, and ordered relaxation in `finish()`).
- **`semantic_fallback.py` (`MiniLMSemanticFallback`):** Lazy offline `onnxruntime` bi-encoder using quantized `Xenova/all-MiniLM-L6-v2` (Apache-2.0, `models/minilm/model_int8.onnx`). Stays unloaded during `observe()` and wakes only inside `finish()` when Tier-1 misses a category/colour or needs candidate re-ranking.
- **`demo_server.py` & `demo_ui.html`:** Local HTTP server comparing `MidCue` against `BaselineAgent` word-by-word with live decision reasons, `max_wasted_searches` slider, dataset benchmark runner, and offline `faster-whisper` speech-to-text.

## Tunable Search Budget

Set `ANTICIPATORY_MAX_WASTE` (or pass `max_wasted_searches` to `Agent`) to trade off wasted searches against proactive mid-stream prefetching:

| `max_wasted_searches` | Accuracy | Wrong Commits | Searches/Req | Earliness | Score |
|---|---|---|---|---|---|
| `0` (default) | `1.000` | `0` | `1.00` (`0.00` wasted) | `1.26` words (`8.6%`) | **`45.2`** |
| `1` | `1.000` | `0` | `1.08` (`0.08` wasted) | `1.26` words (`8.6%`) | **`45.0`** |
| `2` | `1.000` | `0` | `1.08` (`0.08` wasted) | `1.26` words (`8.6%`) | **`45.0`** |
| `4` | `1.000` | `0` | `1.08` (`0.08` wasted) | `1.26` words (`8.6%`) | **`45.0`** |

## Benchmark Results on `dev.jsonl` (300 requests)

| Metric | Baseline | MidCue |
|---|---|---|
| **Score** | `20.0` | **`45.2`** |
| **Accuracy** | `0.527` | **`1.000`** |
| **Wrong Commits** | `0` | **`0`** |
| **Wasted Searches** | `0.53` | **`0.00`** |
| **Earliness** | `0.0%` | **`8.6%` (`1.26` words)** |

By tag: `correction` **47.5** · `late_constraint` **46.5** · `code_mixed` **45.1** · `plain` **44.4** (all `1.000` accuracy, `0` wrong commits).

## Open-Source Attribution
- Tier-2 semantic fallback uses quantized [`Xenova/all-MiniLM-L6-v2`](https://huggingface.co/Xenova/all-MiniLM-L6-v2) (`sentence-transformers/all-MiniLM-L6-v2`, Apache-2.0) via `onnxruntime` and `tokenizers`.
- Live offline voice transcription uses [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (MIT).
