"""MidCue: anticipatory shopping agent for streaming word-by-word requests.

Extracts filters incrementally, gates speculative searches via tools.search,
and commits early only when a single SKU is pinned and safe against corrections.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from nlu import ParseState, StreamingNLU, clean_token
from search import CATALOGUE_PATH
from semantic_fallback import MiniLMSemanticFallback

SIZELESS_CATEGORIES_DEFAULT: Set[str] = {"backpacks", "caps", "headphones", "watches", "wallets"}

STOPWORDS = {
    "hi", "hey", "hello", "i", "im", "id", "am", "want", "need", "looking", "for",
    "show", "me", "get", "can", "you", "find", "do", "have", "any", "a", "an",
    "the", "in", "by", "from", "only", "brand", "of", "with", "to", "is", "its",
    "make", "sure", "that", "it", "if", "please", "thanks", "thank", "uh", "um",
    "hmm", "like", "and", "also", "oh", "one", "more", "thing", "ek", "mujhe",
    "mere", "liye", "bhaiya", "dikhao", "na", "kya", "aapke", "paas", "hai",
    "milega", "chahiye", "ka", "ke", "ki", "wala", "aur", "haan", "baat",
}


class Agent:
    """Anticipatory shopping agent compatible with evaluate.py."""

    def __init__(
        self,
        tools,
        max_wasted_searches: Optional[int] = None,
        commit_mode: str = "safe",
        commit_threshold: float = 0.90,
        catalogue_path: Path = CATALOGUE_PATH,
    ):
        self.tools = tools

        env_waste = os.environ.get("ANTICIPATORY_MAX_WASTE")
        if max_wasted_searches is not None:
            self.max_wasted_searches = max(0, int(max_wasted_searches))
        elif env_waste is not None:
            self.max_wasted_searches = max(0, int(env_waste))
        else:
            self.max_wasted_searches = 0

        self.commit_mode = os.environ.get("ANTICIPATORY_COMMIT_MODE", commit_mode)
        self.commit_threshold = float(
            os.environ.get("ANTICIPATORY_COMMIT_THRESH", commit_threshold)
        )

        # Read schema vocabularies offline; runtime SKU lookups always use tools.search
        brands: Set[str] = set()
        categories: Set[str] = set()
        colours: Set[str] = set()
        sized_categories: Set[str] = set()

        with open(catalogue_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                brands.add(row["brand"])
                categories.add(row["category"])
                colours.add(row["colour"])
                if row["size"].strip():
                    sized_categories.add(row["category"])

        self.sizeless_categories = categories - sized_categories
        if not self.sizeless_categories:
            self.sizeless_categories = set(SIZELESS_CATEGORIES_DEFAULT)

        self.nlu = StreamingNLU(brands=brands, categories=categories, colours=colours)
        self.semantic = MiniLMSemanticFallback(catalogue_path=catalogue_path)
        self.state: Optional[ParseState] = None

    def start(self, request_id: str) -> None:
        self.request_id = request_id
        self.state = ParseState()
        self.word_idx = 0
        self.searches_used = 0
        self.last_searched_key: Optional[Tuple] = None
        self.last_hits: List[dict] = []
        self.shelf_key: Optional[Tuple] = None
        self.shelf_hits: List[dict] = []
        self.shelf_complete: bool = False
        self.committed_id: Optional[str] = None
        self.tier2_used: bool = False
        self.unique_since_step: Optional[int] = None
        self.unique_candidate_id: Optional[str] = None

    def _filter_key(self, filters: Dict[str, object]) -> Tuple:
        return tuple(sorted((k, str(v)) for k, v in filters.items() if v is not None))

    def _query_text(self) -> str:
        """Content words so far for keyword tie-breaking inside tools.search."""
        toks = [
            clean_token(w)
            for w in self.state.raw_words
            if clean_token(w) and clean_token(w) not in STOPWORDS
        ]
        return " ".join(toks)

    def _can_search_speculatively(self) -> bool:
        max_total = 1 + self.max_wasted_searches
        if self.searches_used >= max_total:
            return False
        ready_safe = self.state.in_closing or self.state.in_tail or self.state.twist_done
        # With zero waste budget, hold the single search until a commit-safe state starts
        if self.max_wasted_searches == 0 and not ready_safe and self.commit_mode != "aggressive":
            return False
        # Reserve 1 final verification search if we haven't reached a commit-safe state yet
        if self.max_wasted_searches >= 1 and not ready_safe:
            if self.searches_used >= max_total - 1:
                return False
        return True

    def _invalidate_stale_hits(self, active: Dict[str, object]) -> None:
        """Drop cached search results if current filters contradict them, else filter locally."""
        if not self.shelf_hits or self.shelf_key is None:
            return
        key = self._filter_key(active)
        if key == self.last_searched_key:
            return
        prev_dict = dict(self.shelf_key)
        # If any previously searched filter changed or was removed, shelf is stale
        for k, v in prev_dict.items():
            if k == "max_price":
                cur_mp = active.get("max_price")
                if cur_mp is None or int(cur_mp) > int(v):
                    self.shelf_hits = []
                    self.shelf_key = None
                    self.shelf_complete = False
                    self.last_hits = []
                    self.last_searched_key = None
                    return
            elif str(active.get(k)) != v:
                self.shelf_hits = []
                self.shelf_key = None
                self.shelf_complete = False
                self.last_hits = []
                self.last_searched_key = None
                return
        # If previous page was truncated at k, we cannot safely narrow locally
        if not self.shelf_complete:
            self.last_hits = []
            self.last_searched_key = None
            return
        filtered = []
        for cand in self.shelf_hits:
            mp = active.get("max_price")
            sz = active.get("size")
            br = active.get("brand")
            cl = active.get("colour")
            ct = active.get("category")
            if (
                (mp is None or cand["price"] <= int(mp))
                and (sz is None or cand["size"].lower() == str(sz).lower())
                and (br is None or cand["brand"].lower() == str(br).lower())
                and (cl is None or cand["colour"].lower() == str(cl).lower())
                and (ct is None or cand["category"].lower() == str(ct).lower())
            ):
                filtered.append(cand)
        self.last_hits = filtered
        # Keep shelf_hits intact even if filtered is temporarily empty (e.g. open_phrase)
        self.last_searched_key = key if filtered else None

    def _should_trigger_search(self, active: Dict[str, object]) -> bool:
        if not active:
            return False
        if self.state.in_correction or self.state.pending_number or self.state.in_late_constraint or self.state.open_phrase:
            return False

        key = self._filter_key(active)
        if key == self.last_searched_key:
            return False

        # If we already narrowed to 1 item earlier and only added max_price
        # (not changed any slot), check cached hit locally first!
        if (
            len(self.last_hits) == 1
            and self.last_searched_key is not None
        ):
            prev_dict = dict(self.last_searched_key)
            # Check if all previous filters still match with identical values
            unchanged = all(str(active.get(k)) == v for k, v in prev_dict.items())
            if unchanged:
                cand = self.last_hits[0]
                mp = active.get("max_price")
                sz = active.get("size")
                br = active.get("brand")
                cl = active.get("colour")
                ct = active.get("category")
                still_ok = (
                    (mp is None or cand["price"] <= int(mp))
                    and (sz is None or cand["size"].lower() == str(sz).lower())
                    and (br is None or cand["brand"].lower() == str(br).lower())
                    and (cl is None or cand["colour"].lower() == str(cl).lower())
                    and (ct is None or cand["category"].lower() == str(ct).lower())
                )
                if still_ok:
                    return False

        # Information sufficiency threshold before spending a search
        cat = active.get("category")
        is_sizeless = cat in self.sizeless_categories
        n_cat_slots = sum(
            1 for k in ("category", "colour", "size", "brand") if active.get(k) is not None
        )
        has_budget = active.get("max_price") is not None

        if (self.state.in_closing or self.state.in_tail) and len(active) >= 2:
            return True
        if self.state.twist_done and (n_cat_slots >= 3 or (is_sizeless and len(active) >= 2) or (len(active) >= 3 and has_budget)):
            return True
        if is_sizeless and n_cat_slots >= 3:
            return True
        if is_sizeless and n_cat_slots >= 2 and has_budget:
            return True
        if n_cat_slots >= 4:
            return True
        if n_cat_slots >= 3 and has_budget:
            return True
        return False

    def _run_search(self, filters: Dict[str, object], k: int = 100) -> List[dict]:
        self.searches_used += 1
        key = self._filter_key(filters)
        self.last_searched_key = key
        self.last_hits = self.tools.search(self._query_text(), filters, k=k)
        self.shelf_key = key
        self.shelf_hits = list(self.last_hits)
        self.shelf_complete = len(self.last_hits) < k
        return self.last_hits

    def _compute_confidence(self, active: Dict[str, object], hits: List[dict]) -> float:
        """Rule-gated confidence score that committing hits[0] now will hold."""
        conf, _ = self._compute_confidence_with_reason(active, hits)
        return conf

    def _compute_confidence_with_reason(
        self, active: Dict[str, object], hits: List[dict]
    ) -> Tuple[float, str]:
        """Return (confidence, short UI explanation) for the current prefix state."""
        raw_last = self.state.raw_words[-1].rstrip() if self.state.raw_words else ""
        ends_pause = raw_last.endswith((".", ",", ";", ":"))

        if self.state.in_correction:
            return (0.15 if hits else 0.0), "Paused: correction in progress"
        if self.state.in_late_constraint:
            return (0.15 if hits else 0.0), "Paused: late constraint arriving"
        if self.state.pending_number:
            return (0.15 if hits else 0.0), "Paused: bare number lookahead"
        if self.state.open_phrase:
            return (0.15 if hits else 0.0), "Paused: open number/modifier phrase"
        if not hits:
            return 0.0, "Gathering filters"
        if self.state.trailing_blocker:
            msg = "Paused: clause boundary" if ends_pause else "Paused: filter cue / opener"
            return 0.15, msg

        n_hits = len(hits)
        if n_hits > 1:
            # Ambiguous product set — unsafe to commit
            return max(0.05, 0.55 / n_hits), f"Held: {n_hits} models match (needs price/filter)"

        # n_hits == 1: unique candidate in the remote catalogue!
        steps_since_update = self.word_idx - self.state.last_update_step

        if (self.state.in_closing or self.state.in_tail) and not ends_pause:
            return 0.99, "Closing tail detected (safe commit)"

        if self.commit_mode == "closing_only":
            return 0.78, "Held: waiting for closing cue"

        if self.state.twist_done and not ends_pause:
            return 0.96, "Twist resolved (safe commit)"

        if self.commit_mode == "aggressive":
            if ends_pause:
                return 0.70, "Paused: clause boundary"
            if steps_since_update >= 1:
                return 0.94, "Aggressive commit"
            return 0.85, "Held: just updated slot"

        # Default "safe" mode:
        if ends_pause:
            return 0.82, "Paused: clause boundary"

        cat = active.get("category")
        is_sizeless = cat in self.sizeless_categories
        all_cat_filled = (
            active.get("category") is not None
            and active.get("colour") is not None
            and active.get("brand") is not None
            and (is_sizeless or active.get("size") is not None)
        )
        # If unique for >= 2 subsequent non-correction words (and not ending on pause)
        if self.unique_since_step is not None:
            stable_for = self.word_idx - self.unique_since_step
            if stable_for >= 2 and all_cat_filled and steps_since_update >= 1:
                return 0.93, "Stable unique SKU"
            if stable_for >= 3 and steps_since_update >= 1:
                return 0.92, "Stable unique SKU"
        return 0.80, "Held: 1 SKU matched (waiting for tail)"

    def observe(self, word: str) -> Optional[dict]:
        self.word_idx += 1
        self.nlu.feed_word(self.state, word)
        active = self.state.active_filters()
        self._invalidate_stale_hits(active)

        if self._should_trigger_search(active) and self._can_search_speculatively():
            self._run_search(active, k=100)

        # Track stability of unique hit
        if len(self.last_hits) == 1 and not self.state.in_correction and not self.state.pending_number:
            cid = self.last_hits[0]["product_id"]
            if cid != self.unique_candidate_id:
                self.unique_candidate_id = cid
                self.unique_since_step = self.word_idx
        else:
            self.unique_candidate_id = None
            self.unique_since_step = None

        conf, reason = self._compute_confidence_with_reason(active, self.last_hits)

        out: Dict[str, object] = {
            "filters": dict(self.state.filters),
            "confidence": round(conf, 3),
            "reason": reason,
        }

        if (
            self.committed_id is None
            and len(self.last_hits) == 1
            and conf >= self.commit_threshold
        ):
            self.committed_id = self.last_hits[0]["product_id"]
            out["commit"] = self.committed_id
            out["reason"] = f"COMMITTED · {reason}"

        return out

    def finish(self) -> Optional[str]:
        active = self.state.active_filters()
        key = self._filter_key(active)

        # Fast path: already matched a single SKU or covered complete shelf
        if key == self.last_searched_key and self.last_hits:
            if len(self.last_hits) == 1:
                return self.last_hits[0]["product_id"]
            ranked, used = self.semantic.rerank_candidates(self._query_text(), self.last_hits)
            if used:
                self.tier2_used = True
            return ranked[0]["product_id"]

        # Tier-2 semantic slot recovery if category was missed completely by rules
        q = self._query_text()
        if active.get("category") is None and q:
            inferred_cat = self.semantic.infer_category(q)
            if inferred_cat is not None:
                active = dict(active, category=inferred_cat)
                self.state.filters["category"] = inferred_cat
                self.tier2_used = True

        # Run final verification search with full request
        if active or q:
            hits = self.tools.search(q, active, k=15)
            if hits:
                if len(hits) > 1:
                    hits, used = self.semantic.rerank_candidates(q, hits)
                    if used:
                        self.tier2_used = True
                return hits[0]["product_id"]

        # Tier-2 colour fallback if over-constrained or unparsed colour phrasing
        if active.get("colour") is None and q:
            inferred_col = self.semantic.infer_colour(q)
            if inferred_col is not None:
                trial = dict(active, colour=inferred_col)
                hits = self.tools.search(q, trial, k=15)
                if hits:
                    self.tier2_used = True
                    return hits[0]["product_id"]

        # Graceful fallback relaxation if an unseen edge case over-constrained search
        relax_order = ("max_price", "brand", "size", "colour", "category")
        relaxed = dict(active)
        for drop in relax_order:
            if drop in relaxed:
                relaxed.pop(drop)
                hits = self.tools.search(q, relaxed, k=10)
                if hits:
                    if len(hits) > 1:
                        hits, used = self.semantic.rerank_candidates(q, hits)
                        if used:
                            self.tier2_used = True
                    return hits[0]["product_id"]

        if self.last_hits:
            return self.last_hits[0]["product_id"]
        return None
