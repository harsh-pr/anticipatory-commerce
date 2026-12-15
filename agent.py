"""MidCue: anticipatory shopping agent for streaming word-by-word requests.

Extracts filters incrementally, gates speculative searches via tools.search,
and commits early only when a single SKU is pinned and safe against corrections.
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import search
from nlu import (
    BUDGET_POST_CUES,
    BUDGET_PRE_CUES,
    COLOUR_SYNONYMS,
    CONDITIONAL_COLOUR_SYNONYMS,
    CORRECTION_OPENERS,
    CORRECTION_SINGLE,
    FILTER_INTRODUCERS,
    FRACTION_PREFIXES,
    GLUED_BUDGET_RE,
    GLUED_MIN_BUDGET_RE,
    GLUED_SIZE_RE,
    MIN_BUDGET_PRE_CUES,
    SCALE_WORDS,
    SIZE_POST_CUES,
    SIZE_PRE_CUES,
    SIZE_SYNONYMS,
    TENS_WORDS,
    UNIT_WORDS,
    ParseState,
    StreamingNLU,
    clean_token,
)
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
        catalogue_path: Optional[Path] = None,
    ):
        self.tools = tools
        cat_path = Path(catalogue_path) if catalogue_path is not None else Path(search.CATALOGUE_PATH)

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
        numeric_sizes: Set[str] = set()
        extra_sizes: Set[str] = set()
        category_sizes: Dict[str, Set[str]] = {}

        with open(cat_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                brands.add(row["brand"])
                cat_val = row["category"]
                categories.add(cat_val)
                colours.add(row["colour"])
                sz = row["size"].strip()
                cat_key = cat_val.lower()
                if cat_key not in category_sizes:
                    category_sizes[cat_key] = set()
                if sz:
                    sized_categories.add(cat_val)
                    category_sizes[cat_key].add(sz)
                    if sz.replace(".", "", 1).isdigit():
                        numeric_sizes.add(sz)
                    else:
                        extra_sizes.add(sz)

        self.sizeless_categories = categories - sized_categories
        if not self.sizeless_categories:
            self.sizeless_categories = set(SIZELESS_CATEGORIES_DEFAULT)

        self.nlu = StreamingNLU(
            brands=brands,
            categories=categories,
            colours=colours,
            numeric_sizes=numeric_sizes,
            extra_sizes=extra_sizes,
            category_sizes=category_sizes,
        )
        self.semantic = MiniLMSemanticFallback(catalogue_path=cat_path)
        self._cat_noise_tokens: Set[str] = self._build_cat_noise_tokens(
            brands=brands,
            colours=colours,
            numeric_sizes=numeric_sizes,
            extra_sizes=extra_sizes,
        )
        self.state: Optional[ParseState] = None

    @staticmethod
    def _build_cat_noise_tokens(
        brands: Set[str],
        colours: Set[str],
        numeric_sizes: Set[str],
        extra_sizes: Set[str],
    ) -> Set[str]:
        noise: Set[str] = set(STOPWORDS)
        for col in list(colours) + list(COLOUR_SYNONYMS.keys()) + list(CONDITIONAL_COLOUR_SYNONYMS.keys()):
            noise.update(col.lower().split())
        for br in brands:
            noise.update(br.lower().split())
        for sz in list(extra_sizes) + list(numeric_sizes) + list(SIZE_SYNONYMS.keys()):
            noise.update(sz.lower().split())
        for word_set in (
            BUDGET_PRE_CUES, MIN_BUDGET_PRE_CUES, BUDGET_POST_CUES,
            SIZE_PRE_CUES, SIZE_POST_CUES, TENS_WORDS, SCALE_WORDS,
            FRACTION_PREFIXES, CORRECTION_SINGLE, CORRECTION_OPENERS,
        ):
            noise.update(word_set)
        # Keep English "tees" (= t-shirts) intact while stripping pure number words
        noise.update(w for w in UNIT_WORDS if w != "tees")
        noise.update({
            "asap", "soon", "today", "week", "bhai", "yaar", "bro", "sister",
            "brother", "mom", "dad", "father", "mother", "friend",
            "most", "least", "more", "less", "than", "higher", "lower", "greater", "costlier",
            "exceeding", "no", "not", "sorry", "oops", "wait", "actually", "meant",
            "say", "instead", "change", "switch", "cancel", "rephrase", "item",
            "product", "colour", "color", "size", "max", "budget", "maximum",
            "minimum", "at", "within", "upto", "up", "about", "around", "spending",
            "should", "be", "has", "have", "had", "i'd", "i'm", "i'll", "it's",
            "small", "medium", "large", "xxl", "xxs", "xl", "xs", "single",
            "double", "queen", "king", "litre", "liter", "litres", "liters",
        })
        return noise

    def _semantic_category_query(self) -> str:
        """Build a clean query keeping product-category cues without colour/brand/budget noise."""
        out: List[str] = []
        for raw in self.state.raw_words:
            t = clean_token(raw)
            if not t or t in self._cat_noise_tokens:
                continue
            if re.search(r"\d", t):
                continue
            out.append(t)
        return " ".join(out)

    def start(self, request_id: str) -> None:
        self.request_id = request_id
        self.state = ParseState()
        self.word_idx = 0
        self.searches_used = 0
        self.last_searched_key: Optional[Tuple] = None
        self.last_excluded_key: Tuple = ()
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

    def _excluded_key(self, excluded: Dict[str, Set[str]]) -> Tuple:
        return tuple(sorted((k, tuple(sorted(v))) for k, v in excluded.items() if v))

    def _matches_filters(
        self, cand: dict, active: Dict[str, object], excluded: Dict[str, Set[str]]
    ) -> bool:
        mp = active.get("max_price")
        mnp = active.get("min_price")
        sz = active.get("size")
        br = active.get("brand")
        cl = active.get("colour")
        ct = active.get("category")
        if not (
            (mp is None or cand["price"] <= int(mp))
            and (mnp is None or cand["price"] >= int(mnp))
            and (sz is None or cand["size"].lower() == str(sz).lower())
            and (br is None or cand["brand"].lower() == str(br).lower())
            and (cl is None or cand["colour"].lower() == str(cl).lower())
            and (ct is None or cand["category"].lower() == str(ct).lower())
        ):
            return False
        for k, vals in excluded.items():
            if vals and str(cand.get(k, "")).lower() in {v.lower() for v in vals}:
                return False
        return True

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
        excl_key = self._excluded_key(self.state.excluded)
        if key == self.last_searched_key and excl_key == self.last_excluded_key:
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
                    self.last_excluded_key = ()
                    return
            elif k == "min_price":
                cur_mnp = active.get("min_price")
                if cur_mnp is None or int(cur_mnp) < int(v):
                    self.shelf_hits = []
                    self.shelf_key = None
                    self.shelf_complete = False
                    self.last_hits = []
                    self.last_searched_key = None
                    self.last_excluded_key = ()
                    return
            elif str(active.get(k)) != v:
                self.shelf_hits = []
                self.shelf_key = None
                self.shelf_complete = False
                self.last_hits = []
                self.last_searched_key = None
                self.last_excluded_key = ()
                return
        # If previous page was truncated at k, we cannot safely narrow locally
        if not self.shelf_complete:
            self.last_hits = []
            self.last_searched_key = None
            self.last_excluded_key = ()
            return
        filtered = [
            cand for cand in self.shelf_hits
            if self._matches_filters(cand, active, self.state.excluded)
        ]
        self.last_hits = filtered
        # Keep shelf_hits intact even if filtered is temporarily empty (e.g. open_phrase)
        self.last_searched_key = key if filtered else None
        self.last_excluded_key = excl_key if filtered else ()

    def _should_trigger_search(self, active: Dict[str, object]) -> bool:
        if not active:
            return False
        if self.state.in_correction or self.state.pending_number or self.state.in_late_constraint or self.state.open_phrase:
            return False

        key = self._filter_key(active)
        excl_key = self._excluded_key(self.state.excluded)
        if key == self.last_searched_key and excl_key == self.last_excluded_key:
            return False

        # If we already narrowed to 1 item earlier and only added price/exclusions
        # (not changed any slot), check cached hit locally first!
        if (
            len(self.last_hits) == 1
            and self.last_searched_key is not None
        ):
            prev_dict = dict(self.last_searched_key)
            unchanged = all(str(active.get(k)) == v for k, v in prev_dict.items())
            if unchanged and self._matches_filters(self.last_hits[0], active, self.state.excluded):
                return False

        # Information sufficiency threshold before spending a search
        cat = active.get("category")
        if cat is None:
            # Without a category, a search usually hits many unrelated items and
            # finish() must still recover the category via MiniLM. Only search early
            # when all 3 remaining non-category facets pin down a specific shelf.
            n_non_cat = sum(1 for k in ("colour", "size", "brand") if active.get(k) is not None)
            if n_non_cat < 3:
                return False

        is_sizeless = cat in self.sizeless_categories
        n_cat_slots = sum(
            1 for k in ("category", "colour", "size", "brand") if active.get(k) is not None
        )
        has_budget = active.get("max_price") is not None or active.get("min_price") is not None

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
        self.last_excluded_key = self._excluded_key(self.state.excluded)
        raw_hits = self.tools.search(self._query_text(), filters, k=k)
        self.shelf_key = key
        self.shelf_hits = list(raw_hits)
        self.shelf_complete = len(raw_hits) < k
        self.last_hits = [
            cand for cand in raw_hits
            if self._matches_filters(cand, filters, self.state.excluded)
        ]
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

    def _pick_hit(self, query_text: str, hits: List[dict]) -> str:
        """Select the top product from hits, using Tier-2 semantic re-ranking when ambiguous."""
        if len(hits) > 1:
            hits, used = self.semantic.rerank_candidates(query_text, hits)
            if used:
                self.tier2_used = True
        return hits[0]["product_id"]

    def _search_filtered(
        self, query_text: str, filters: Dict[str, object], k: int = 15, apply_exclusions: bool = True
    ) -> List[dict]:
        excluded = self.state.excluded if apply_exclusions else {}
        fetch_k = max(k, 50) if excluded else k
        hits = self.tools.search(query_text, filters, k=fetch_k)
        if not excluded:
            return hits
        return [h for h in hits if self._matches_filters(h, filters, excluded)]

    def finish(self) -> Optional[str]:
        active = self.state.active_filters()
        key = self._filter_key(active)
        excl_key = self._excluded_key(self.state.excluded)
        q = self._query_text()

        # Fast path: already matched a single SKU, or category was explicitly parsed
        # on the exact same shelf search. When category is still None and multiple
        # hits matched, run Tier-2 semantic category recovery first.
        if (
            key == self.last_searched_key
            and excl_key == self.last_excluded_key
            and self.last_hits
            and (active.get("category") is not None or len(self.last_hits) == 1)
        ):
            return self._pick_hit(q, self.last_hits)

        # Tier-2 semantic slot recovery if category was missed completely by rules
        explicit_active = dict(active)
        inferred_cats: List[str] = []
        compat_cats: Optional[Set[str]] = None
        if explicit_active.get("size") is not None and self.nlu.category_sizes:
            sz_low = str(explicit_active["size"]).lower()
            matched_sz_cats = {
                c for c, szs in self.nlu.category_sizes.items()
                if szs and sz_low in {s.lower() for s in szs}
            }
            if matched_sz_cats:
                compat_cats = matched_sz_cats

        # Helper to reuse complete cached shelf locally without spending an extra search
        def _local_shelf_filter(trial_filters: Dict[str, object]) -> List[dict]:
            if not (self.shelf_complete and self.shelf_key is not None and self.shelf_hits):
                return []
            prev_dict = dict(self.shelf_key)
            for pk, pv in prev_dict.items():
                if pk == "max_price":
                    if trial_filters.get("max_price") is None or int(trial_filters["max_price"]) > int(pv):
                        return []
                elif pk == "min_price":
                    if trial_filters.get("min_price") is None or int(trial_filters["min_price"]) < int(pv):
                        return []
                elif str(trial_filters.get(pk)) != pv:
                    return []
            return [h for h in self.shelf_hits if self._matches_filters(h, trial_filters, self.state.excluded)]

        if active.get("category") is None and q:
            # With >= 2 explicit non-category constraints, fetch the filtered shelf ONCE (k=100)
            # so MiniLM only ranks categories that genuinely exist in stock under those constraints
            # (zero multi-category probe waste!).
            if len(explicit_active) >= 2 and not self.shelf_complete:
                self._run_search(explicit_active, k=100)

            cat_q = self._semantic_category_query() or q
            can_use_shelf = bool(self.shelf_complete and _local_shelf_filter(explicit_active))
            if can_use_shelf:
                avail_cats = {h["category"].lower() for h in _local_shelf_filter(explicit_active)}
                if compat_cats is not None:
                    avail_cats = (avail_cats & compat_cats) or avail_cats
                inferred_cats = self.semantic.infer_categories(
                    cat_q, min_sim=0.22, top_k=3, max_drop=0.12, allowed_categories=avail_cats
                )
            else:
                inferred_cats = self.semantic.infer_categories(
                    cat_q, allowed_categories=compat_cats
                )
                if not inferred_cats and compat_cats is not None:
                    inferred_cats = self.semantic.infer_categories(cat_q)

            if inferred_cats:
                active = dict(explicit_active, category=inferred_cats[0])
                self.state.filters["category"] = inferred_cats[0]
                self.tier2_used = True

        # Run final verification search with full request (or reuse complete local shelf)
        can_reuse_complete = bool(self.shelf_complete and _local_shelf_filter(explicit_active))
        if active or q:
            hits = _local_shelf_filter(active)
            if not hits and not can_reuse_complete:
                fetch_k = 15 if active.get("category") is not None else 30
                hits = self._search_filtered(q, active, k=fetch_k)
            if hits:
                return self._pick_hit(q, hits)

        # Try runner-up Tier-2 categories with explicit user filters before relaxing anything
        for alt_cat in inferred_cats[1:]:
            trial = dict(explicit_active, category=alt_cat)
            hits = _local_shelf_filter(trial) if can_reuse_complete else self._search_filtered(q, trial, k=15)
            if hits:
                self.state.filters["category"] = alt_cat
                self.tier2_used = True
                return self._pick_hit(q, hits)

        # Tier-2 colour fallback if over-constrained or unparsed colour phrasing
        if active.get("colour") is None and q:
            inferred_col = self.semantic.infer_colour(q)
            if inferred_col is not None and inferred_col.lower() not in {
                v.lower() for v in self.state.excluded.get("colour", set())
            }:
                trial = dict(active, colour=inferred_col)
                hits = _local_shelf_filter(trial) or self._search_filtered(q, trial, k=15)
                if hits:
                    self.state.filters["colour"] = inferred_col
                    self.tier2_used = True
                    return self._pick_hit(q, hits)

        # Graceful fallback relaxation: drop an unrequested Tier-2 category guess
        # before dropping explicit size, brand, or colour constraints.
        relax_order = (
            ("category", "min_price", "max_price", "size", "brand", "colour")
            if inferred_cats
            else ("min_price", "max_price", "brand", "size", "colour", "category")
        )
        relaxed = dict(active)
        for drop in relax_order:
            if drop in relaxed:
                relaxed.pop(drop)
                if drop == "category" and inferred_cats:
                    self.state.filters["category"] = None
                hits = _local_shelf_filter(relaxed) or self._search_filtered(q, relaxed, k=10)
                if hits:
                    return self._pick_hit(q, hits)

        # If exclusions over-constrained all searches, drop exclusions as last resort
        if self.state.excluded:
            hits = self._search_filtered(q, active, k=10, apply_exclusions=False)
            if hits:
                return self._pick_hit(q, hits)

        if self.last_hits:
            return self.last_hits[0]["product_id"]
        return None
