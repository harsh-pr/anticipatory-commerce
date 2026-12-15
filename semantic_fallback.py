"""Lazy Tier-2 semantic fallback using all-MiniLM-L6-v2 INT8 ONNX.

Stays asleep during streaming observe() and loads only inside finish() when
Tier-1 rules leave a missing category/colour or return multiple candidates.
Stores schema-level category/colour prototypes only (zero product IDs).
"""
from __future__ import annotations

import csv
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = HERE / "models" / "minilm"

_NON_DESC_WORDS = {
    "show", "me", "need", "want", "looking", "for", "get", "can", "you", "find",
    "have", "any", "do", "please", "thanks", "thank", "under", "below", "within",
    "max", "upto", "up", "to", "less", "more", "than", "budget", "price", "rs",
    "rupees", "inr", "size", "sized", "uk", "waist", "brand", "only", "from",
    "by", "in", "with", "the", "a", "an", "my", "no", "sorry", "oops", "wait",
    "actually", "make", "change", "that", "it", "this", "and", "also", "oh",
}


class MiniLMSemanticFallback:
    """Offline ONNX MiniLM bi-encoder for unseen-word slot recovery & re-ranking."""

    def __init__(self, catalogue_path: Path, model_dir: Path = DEFAULT_MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.categories: List[str] = []
        self.colours: List[str] = []
        self.category_texts: List[str] = []
        self.colour_texts: List[str] = []
        self._build_schema_texts(catalogue_path)

        self._session = None
        self._tokenizer = None
        self._load_failed = False
        self._cat_vecs = None
        self._col_vecs = None

    def _build_schema_texts(self, catalogue_path: Path) -> None:
        cat_word_scores: Dict[str, Counter] = defaultdict(Counter)
        colours_set = set()
        colours_words = set()
        brands_words = set()
        size_words = {
            "small", "medium", "large", "single", "double", "queen", "king",
            "free", "one", "xxl", "xxs", "ml",
        }

        with open(catalogue_path, newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        for r in rows:
            if r.get("brand"):
                for bw in re.findall(r"[a-z]{2,}", r["brand"].strip().lower()):
                    brands_words.add(bw)
            if r.get("colour"):
                col = r["colour"].strip()
                colours_set.add(col)
                for cw in re.findall(r"[a-z]{3,}", col.lower()):
                    colours_words.add(cw)
            if r.get("size"):
                for sw in re.findall(r"[a-z]{3,}", r["size"].strip().lower()):
                    size_words.add(sw)

        exclude_words = brands_words | colours_words | size_words | _NON_DESC_WORDS

        for r in rows:
            cat = r["category"].strip()
            title_words = [
                w for w in re.findall(r"[a-z]{3,}", r.get("title", "").lower())
                if w not in exclude_words
            ]
            desc_words = [
                w for w in re.findall(r"[a-z]{3,}", r.get("description", "").lower())
                if w not in exclude_words
            ]
            # Weight title product nouns higher than generic description adjectives
            for w in title_words:
                cat_word_scores[cat][w] += 3
            for w in desc_words:
                cat_word_scores[cat][w] += 1

        self.categories = sorted(cat_word_scores.keys())
        self.category_texts = [
            f"{cat}: {' '.join(w for w, _ in cat_word_scores[cat].most_common(22))}"
            for cat in self.categories
        ]
        self.colours = sorted(colours_set)
        self.colour_texts = [f"{c} colour shade" for c in self.colours]

    def _ensure_loaded(self) -> bool:
        if self._load_failed:
            return False
        if self._session is not None and self._tokenizer is not None:
            return True

        model_path = self.model_dir / "model_int8.onnx"
        tok_path = self.model_dir / "tokenizer.json"
        if not model_path.exists() or not tok_path.exists():
            self._load_failed = True
            return False

        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._tokenizer = Tokenizer.from_file(str(tok_path))
            self._tokenizer.enable_truncation(max_length=64)
            self._tokenizer.enable_padding(length=None)
            self._cat_vecs = self._encode(self.category_texts)
            self._col_vecs = self._encode(self.colour_texts)
            return True
        except Exception:
            self._load_failed = True
            return False

    def _encode(self, texts: List[str]):
        import numpy as np

        encs = self._tokenizer.encode_batch(texts)
        input_ids = np.array([e.ids for e in encs], dtype=np.int64)
        attention_mask = np.array([e.attention_mask for e in encs], dtype=np.int64)
        token_type_ids = np.array([e.type_ids for e in encs], dtype=np.int64)

        outputs = self._session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
            },
        )[0]

        mask = attention_mask[..., None].astype(np.float32)
        pooled = (outputs * mask).sum(axis=1) / np.clip(mask.sum(axis=1), 1e-9, None)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        return pooled / np.clip(norms, 1e-9, None)

    def infer_categories(
        self,
        query_text: str,
        min_sim: float = 0.28,
        top_k: int = 3,
        max_drop: float = 0.10,
        allowed_categories: Optional[set] = None,
    ) -> List[str]:
        """Return up to top_k plausible categories within max_drop of the top score."""
        if not query_text.strip() or not self._ensure_loaded():
            return []
        q_vec = self._encode([query_text])[0]
        sims = self._cat_vecs @ q_vec
        order = sims.argsort()[::-1]
        allowed_low = {c.lower() for c in allowed_categories} if allowed_categories is not None else None
        filtered = [
            int(idx) for idx in order
            if allowed_low is None or self.categories[int(idx)].lower() in allowed_low
        ]
        if not filtered:
            return []
        best_sim = float(sims[filtered[0]])
        if best_sim < min_sim:
            return []
        out: List[str] = []
        for idx in filtered[:top_k]:
            sim = float(sims[idx])
            if sim >= min_sim and (best_sim - sim) <= max_drop:
                out.append(self.categories[idx])
        return out

    def infer_category(self, query_text: str, min_sim: float = 0.28, min_margin: float = 0.02) -> Optional[str]:
        """Predict canonical category from unseen shopper phrasing."""
        if not query_text.strip() or not self._ensure_loaded():
            return None
        q_vec = self._encode([query_text])[0]
        sims = self._cat_vecs @ q_vec
        order = sims.argsort()[::-1]
        best_i = int(order[0])
        best_sim = float(sims[best_i])
        second_sim = float(sims[int(order[1])]) if len(order) > 1 else 0.0
        if best_sim >= min_sim and (best_sim - second_sim) >= min_margin:
            return self.categories[best_i]
        return None

    def infer_colour(self, query_text: str, min_sim: float = 0.34, min_margin: float = 0.03) -> Optional[str]:
        """Predict canonical colour from unseen colour descriptions."""
        if not query_text.strip() or not self._ensure_loaded():
            return None
        q_vec = self._encode([query_text])[0]
        sims = self._col_vecs @ q_vec
        order = sims.argsort()[::-1]
        best_i = int(order[0])
        best_sim = float(sims[best_i])
        second_sim = float(sims[int(order[1])]) if len(order) > 1 else 0.0
        if best_sim >= min_sim and (best_sim - second_sim) >= min_margin:
            return self.colours[best_i]
        return None

    def rerank_candidates(self, query_text: str, hits: List[dict]) -> Tuple[List[dict], bool]:
        """Re-rank multi-hit candidates using MiniLM semantic similarity + search score."""
        if len(hits) <= 1 or not query_text.strip() or not self._ensure_loaded():
            return hits, False
        cand_texts = [
            f"{h.get('title', '')} ({h.get('colour', '')}). {h.get('description', '')}"
            for h in hits[:20]
        ]
        vecs = self._encode([query_text] + cand_texts)
        q_vec, c_vecs = vecs[0], vecs[1:]
        sims = c_vecs @ q_vec
        scored = []
        for idx, h in enumerate(hits):
            sem = float(sims[idx]) if idx < len(sims) else -1.0
            kw = float(h.get("score", 0))
            scored.append((-(kw * 0.15 + sem), int(h.get("price", 0)), idx, h))
        scored.sort(key=lambda x: (x[0], x[1], x[2]))
        return [x[3] for x in scored], True
