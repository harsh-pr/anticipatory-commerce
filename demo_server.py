"""Local HTTP demo server for MidCue (Anticipatory Commerce Agent).

Run:
    python demo_server.py
    python demo_server.py --benchmark
"""
from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import statistics
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import evaluate
import search
from agent import Agent

HERE = Path(__file__).resolve().parent

# Change "round1" to "round2" (or HERE) to switch the active dataset folder.
DATA_DIR = HERE / "data" / "round1"

WHISPER_MODEL_SIZE = "small"
_whisper_lock = threading.Lock()
_whisper_model = None
_whisper_backend = None

PRESETS = [
    {
        "label": "Plain (Early Commit)",
        "tag": "plain",
        "text": "hi, I want Loomsy navy blue casual sneakers within forty five hundred, size 7 if you have it",
    },
    {
        "label": "Mid-Request Correction",
        "tag": "correction",
        "text": "show me maroon size M, oops, XS Tanaro kurta max 1500 for a wedding",
    },
    {
        "label": "Late Constraint",
        "tag": "late_constraint",
        "text": "show me Sonquil headphones under 7,500, also, in blue for my brother",
    },
    {
        "label": "Hindi-English Code-Mixed",
        "tag": "code_mixed",
        "text": "mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?",
    },
    {
        "label": "Late Correction Trap Avoided",
        "tag": "correction",
        "text": "I need Pacevo navy tshirt medium, below eight hundred. no, change that to large",
    },
]


def _build_presets() -> list[dict]:
    """Select representative preset requests from the active dataset folder."""
    data_path = _active_dataset_path()
    try:
        with open(data_path, encoding="utf-8") as fh:
            reqs = [json.loads(line) for line in fh if line.strip()]
    except OSError:
        return PRESETS

    if not reqs:
        return PRESETS

    picked = []
    used_ids = set()

    def take(label: str, tag_name: str, pred):
        for r in reqs:
            if r.get("id") not in used_ids and pred(r):
                used_ids.add(r.get("id"))
                picked.append({"label": label, "tag": tag_name, "text": r["text"]})
                return

    take("Plain (Early Commit)", "plain", lambda r: not r.get("tags") and len(r.get("words", [])) - r.get("earliest", len(r.get("words", []))) >= 2)
    take("Mid-Request Correction", "correction", lambda r: "correction" in r.get("tags", []))
    take("Late Constraint", "late_constraint", lambda r: "late_constraint" in r.get("tags", []))
    take("Hindi-English Code-Mixed", "code_mixed", lambda r: "code_mixed" in r.get("tags", []))
    take("Late Correction Trap Avoided", "correction", lambda r: "correction" in r.get("tags", []) and len(r.get("words", [])) - r.get("earliest", 0) <= 2)

    # Backfill if the active file has fewer tagged categories
    for r in reqs:
        if len(picked) >= 5:
            break
        if r.get("id") not in used_ids:
            used_ids.add(r.get("id"))
            tags = r.get("tags") or ["sample"]
            picked.append({"label": f"Sample ({tags[0]})", "tag": tags[0], "text": r["text"]})

    return picked or PRESETS


def _active_catalogue_path() -> Path:
    candidate = DATA_DIR / "catalogue.csv"
    return candidate if candidate.exists() else HERE / "catalogue.csv"


def _active_dataset_path() -> Path:
    if (DATA_DIR / "dev.jsonl").exists():
        return DATA_DIR / "dev.jsonl"
    jsonls = sorted(DATA_DIR.glob("*.jsonl")) if DATA_DIR.exists() else []
    if jsonls:
        return jsonls[0]
    return HERE / "dev.jsonl"


def _sync_catalogue() -> tuple[Path, dict]:
    cat_path = _active_catalogue_path()
    # Update both module globals and load_catalogue's default argument so
    # search.search() and BaselineAgent read the active folder without editing starter files.
    search.CATALOGUE_PATH = cat_path
    search.load_catalogue.__defaults__ = (cat_path,)
    search._catalogue = None
    rows = search.load_catalogue(cat_path)
    return cat_path, {row["product_id"]: row for row in rows}


def _size_sort_key(size_val: str) -> tuple[int, int, str]:
    s = size_val.strip()
    if s.isdigit():
        return (0, int(s), s)
    order = {"XXS": 0, "XS": 1, "S": 2, "M": 3, "L": 4, "XL": 5, "XXL": 6, "XXXL": 7}
    upper = s.upper()
    if upper in order:
        return (1, order[upper], upper)
    return (2, 0, upper)


def get_catalogue_payload() -> dict:
    """Return active dataset rows and distinct facet values for the UI browser."""
    cat_path, cat_by_id = _sync_catalogue()
    items = []
    categories, brands, colours, sizes = set(), set(), set(), set()
    prices = []
    for row in cat_by_id.values():
        cat = str(row.get("category") or "").strip()
        brand = str(row.get("brand") or "").strip()
        colour = str(row.get("colour") or "").strip()
        size = str(row.get("size") or "").strip()
        price_raw = str(row.get("price") or "").strip()
        try:
            price = int(float(price_raw)) if price_raw else None
        except ValueError:
            price = None
        if cat:
            categories.add(cat)
        if brand:
            brands.add(brand)
        if colour:
            colours.add(colour)
        if size:
            sizes.add(size)
        if price is not None:
            prices.append(price)
        items.append({
            "product_id": str(row.get("product_id") or "").strip(),
            "title": str(row.get("title") or "").strip(),
            "brand": brand,
            "category": cat,
            "colour": colour,
            "size": size,
            "price": price,
            "description": str(row.get("description") or "").strip(),
        })
    return {
        "data_dir": cat_path.parent.name,
        "count": len(items),
        "facets": {
            "categories": sorted(categories, key=str.lower),
            "brands": sorted(brands, key=str.lower),
            "colours": sorted(colours, key=str.lower),
            "sizes": sorted(sizes, key=_size_sort_key),
            "min_price": min(prices) if prices else None,
            "max_price": max(prices) if prices else None,
        },
        "items": items,
    }


def _build_whisper_prompt(cat_by_id: dict) -> tuple[str, str]:
    brands = sorted({r["brand"] for r in cat_by_id.values() if r.get("brand")})
    cats = sorted({r["category"] for r in cat_by_id.values() if r.get("category")})
    cols = sorted({r["colour"] for r in cat_by_id.values() if r.get("colour")})
    hinglish = (
        "kaala, safed, gulabi, neela, bhura, peela, laal, "
        "saadhe teen hazaar, dhai hazaar, pandrah sau, chahiye, milega, dikhao"
    )
    prompt = (
        "Shopping request for tan leather boots, olive chinos, beige loafers. "
        "Brands: " + ", ".join(brands)
        + ". Categories: " + ", ".join(cats)
        + ". Colours: " + ", ".join(cols)
        + ". Hinglish terms: " + hinglish + "."
    )
    hotwords = ", ".join(brands + cats + cols)
    return prompt, hotwords


def _ensure_cuda_dlls() -> None:
    """Register PyTorch's bundled CUDA DLL folder (e.g. cublas64_12.dll) on Windows."""
    spec = importlib.util.find_spec("torch")
    if not spec or not spec.origin:
        return
    torch_lib = Path(spec.origin).resolve().parent / "lib"
    if not torch_lib.is_dir():
        return
    lib_str = str(torch_lib)
    if lib_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = lib_str + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        try:
            os.add_dll_directory(lib_str)
        except OSError:
            pass


def _get_whisper_model(force_cpu: bool = False):
    global _whisper_model, _whisper_backend
    if _whisper_model is not None and not force_cpu:
        return _whisper_model, _whisper_backend

    with _whisper_lock:
        if _whisper_model is not None and not force_cpu:
            return _whisper_model, _whisper_backend
        _ensure_cuda_dlls()
        from faster_whisper import WhisperModel

        if not force_cpu:
            try:
                _whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cuda", compute_type="float16")
                _whisper_backend = f"faster-whisper ({WHISPER_MODEL_SIZE}, cuda/float16)"
                return _whisper_model, _whisper_backend
            except Exception:
                pass
        _whisper_model = WhisperModel(WHISPER_MODEL_SIZE, device="cpu", compute_type="int8")
        _whisper_backend = f"faster-whisper ({WHISPER_MODEL_SIZE}, cpu/int8)"
    return _whisper_model, _whisper_backend


def transcribe_wav(wav_bytes: bytes) -> dict:
    import numpy as np

    t0 = time.perf_counter()
    _, cat_by_id = _sync_catalogue()
    model, backend = _get_whisper_model()

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        frames = wf.readframes(wf.getnframes())

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        audio = audio.reshape(-1, nch).mean(axis=1)
    if sr != 16000 and len(audio) > 0:
        old_x = np.linspace(0.0, 1.0, len(audio), endpoint=False)
        new_len = max(1, int(round(len(audio) * 16000 / sr)))
        new_x = np.linspace(0.0, 1.0, new_len, endpoint=False)
        audio = np.interp(new_x, old_x, audio).astype(np.float32)

    if len(audio) < 1600:
        return {"text": "", "backend": backend, "latency_ms": 0.0}

    prompt, hotwords = _build_whisper_prompt(cat_by_id)
    try:
        segments, _ = model.transcribe(
            audio, language="en", beam_size=1, vad_filter=True,
            initial_prompt=prompt, hotwords=hotwords,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
    except RuntimeError:
        # Runtime CUDA DLL error -> switch cleanly to CPU int8
        model, backend = _get_whisper_model(force_cpu=True)
        segments, _ = model.transcribe(
            audio, language="en", beam_size=1, vad_filter=True,
            initial_prompt=prompt, hotwords=hotwords,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    return {
        "text": text,
        "backend": backend,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def simulate_stream(text: str, max_waste: int = 0) -> dict:
    cat_path, cat_by_id = _sync_catalogue()
    words = text.strip().split()
    tools = evaluate.Tools()
    agent = Agent(tools, max_wasted_searches=max_waste, catalogue_path=cat_path)
    agent.start("demo-live")

    base_tools = evaluate.Tools()
    baseline = evaluate.BaselineAgent(base_tools)
    baseline.start("demo-live")

    steps = []
    committed_step = None
    committed_id = None
    for idx, word in enumerate(words, 1):
        out = agent.observe(word) or {}
        baseline.observe(word)
        commit_id = out.get("commit")
        if commit_id and committed_id is None:
            committed_id = commit_id
            committed_step = idx
        steps.append(
            {
                "step": idx,
                "word": word,
                "filters": out.get("filters", {}),
                "confidence": out.get("confidence", 0.0),
                "reason": out.get("reason", ""),
                "commit": commit_id,
                "commit_product": cat_by_id.get(commit_id) if commit_id else None,
                "searches_so_far": tools.searches,
                "in_correction": agent.state.in_correction,
                "in_closing": agent.state.in_closing,
            }
        )

    final_id = agent.finish() or committed_id
    base_final = baseline.finish()
    return {
        "words": words,
        "steps": steps,
        "agent": {
            "final_id": final_id,
            "final_product": cat_by_id.get(final_id),
            "final_filters": dict(agent.state.filters),
            "committed_step": committed_step,
            "early_words": (len(words) - committed_step) if committed_step else 0,
            "searches": tools.searches,
            "wasted": max(0, tools.searches - 1),
            "tier2_used": agent.tier2_used,
        },
        "baseline": {
            "final_id": base_final,
            "final_product": cat_by_id.get(base_final),
            "searches": base_tools.searches,
        },
    }


def run_benchmark(max_waste: int = 0) -> dict:
    cat_path, _ = _sync_catalogue()
    data_path = _active_dataset_path()
    with open(data_path, encoding="utf-8") as fh:
        requests = [json.loads(line) for line in fh if line.strip()]

    results, per_word = evaluate.run(
        lambda tools: Agent(tools, max_wasted_searches=max_waste, catalogue_path=cat_path),
        requests,
    )
    summary = evaluate.summarise(results)
    base_results, _ = evaluate.run(evaluate.BaselineAgent, requests)
    base_summary = evaluate.summarise(base_results)

    ms = sorted(per_word)
    mean_ms = 1000.0 * statistics.mean(ms) if ms else 0.0
    p95_ms = 1000.0 * ms[int(0.95 * (len(ms) - 1))] if ms else 0.0

    tags = sorted({t for r in results for t in r["tags"]}) + ["plain"]
    by_tag = {}
    for tag in tags:
        rows = [r for r in results if (tag in r["tags"]) or (tag == "plain" and not r["tags"])]
        if rows:
            t = evaluate.summarise(rows)
            by_tag[tag] = {
                "n": t["requests"],
                "accuracy": round(t["accuracy"], 3),
                "wrong_commits": t["wrong_commits"],
                "earliness_pct": round(100.0 * t["early_share"], 1),
                "score": round(t["score"], 1),
            }

    return {
        "data_dir": str(DATA_DIR.relative_to(HERE)) if DATA_DIR.is_relative_to(HERE) else str(DATA_DIR),
        "dataset": data_path.name,
        "catalogue": cat_path.name,
        "requests": summary["requests"],
        "score": round(summary["score"], 1),
        "baseline_score": round(base_summary["score"], 1),
        "accuracy": round(summary["accuracy"], 3),
        "baseline_accuracy": round(base_summary["accuracy"], 3),
        "wrong_commits": summary["wrong_commits"],
        "early_words": round(summary["early_words"], 2),
        "early_pct": round(100.0 * summary["early_share"], 1),
        "oracle_pct": round(100.0 * summary["oracle_share"], 1) if summary["oracle_share"] is not None else None,
        "searches_per_req": round(summary["searches"], 2),
        "wasted_per_req": round(summary["wasted"], 2),
        "latency_ms": round(mean_ms, 2),
        "p95_ms": round(p95_ms, 2),
        "by_tag": by_tag,
    }


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, obj: dict, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        route = self.path.split("?", 1)[0]
        if route == "/api/presets":
            self._send_json({"presets": _build_presets()})
            return
        if route == "/api/catalogue":
            self._send_json(get_catalogue_payload())
            return
        if route in ("/", "/index.html"):
            html = (HERE / "demo_ui.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b""

        if self.path == "/api/simulate":
            body = json.loads(raw or b"{}")
            text = str(body.get("text", ""))
            max_waste = int(body.get("max_waste", 0))
            self._send_json(simulate_stream(text, max_waste=max_waste))
            return

        if self.path == "/api/benchmark":
            body = json.loads(raw or b"{}")
            max_waste = int(body.get("max_waste", 0))
            try:
                self._send_json(run_benchmark(max_waste=max_waste))
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        if self.path == "/api/transcribe":
            try:
                self._send_json(transcribe_wav(raw))
            except ImportError:
                self._send_json({"error": "faster-whisper not installed"}, status=503)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        self.send_error(404)


def main() -> None:
    ap = argparse.ArgumentParser(description="MidCue anticipatory commerce demo server and benchmark runner.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--benchmark", action="store_true", help="run benchmark on active DATA_DIR and exit")
    ap.add_argument("--max-waste", type=int, default=0)
    args = ap.parse_args()

    if args.benchmark:
        res = run_benchmark(max_waste=args.max_waste)
        print(f"data_dir            {res['data_dir']} ({res['dataset']}, {res['catalogue']})")
        print(f"requests            {res['requests']}")
        print(f"accuracy            {res['accuracy']:.3f}   (baseline {res['baseline_accuracy']:.3f})")
        print(f"wrong commits       {res['wrong_commits']}")
        oracle = f", best possible {res['oracle_pct']}%" if res["oracle_pct"] is not None else ""
        print(f"earliness           {res['early_words']:.2f} words ({res['early_pct']}%{oracle})")
        print(f"searches/request    {res['searches_per_req']:.2f}   (wasted {res['wasted_per_req']:.2f})")
        print(f"latency             {res['latency_ms']:.2f} ms/word, p95 {res['p95_ms']:.2f} ms")
        print(f"SCORE               {res['score']:.1f}   (baseline {res['baseline_score']:.1f})")
        for tag, t in res["by_tag"].items():
            print(f"  {tag:17} {t['n']:4}  acc={t['accuracy']:.3f}  wrong={t['wrong_commits']:2}  early={t['earliness_pct']:5.1f}%  score={t['score']:5.1f}")
        return

    server = ThreadingHTTPServer((args.host, args.port), DemoHandler)
    # Warm Whisper in the background so the first mic click doesn't wait for GPU load
    threading.Thread(target=lambda: _get_whisper_model(), daemon=True).start()
    print(f"MidCue Demo running at http://{args.host}:{args.port}  (DATA_DIR={DATA_DIR})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
