"""Unit tests for StreamingNLU and Anticipatory Commerce Agent."""
import unittest

from agent import Agent
from evaluate import Tools
from nlu import ParseState, StreamingNLU
from search import load_catalogue


class TestStreamingNLUAndAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cat = load_catalogue()
        cls.nlu = StreamingNLU(
            brands={r["brand"] for r in cat},
            categories={r["category"] for r in cat},
            colours={r["colour"] for r in cat},
        )

    def _parse(self, text: str) -> ParseState:
        st = ParseState()
        for w in text.split():
            self.nlu.feed_word(st, w)
        return st

    def test_compound_numbers_and_budget_vs_size(self):
        st = self._parse("hi, I want Loomsy navy blue casual sneakers within forty five hundred, size 7 if you have it")
        self.assertEqual(st.filters["brand"], "Loomsy")
        self.assertEqual(st.filters["colour"], "navy")
        self.assertEqual(st.filters["category"], "sneakers")
        self.assertEqual(st.filters["max_price"], 4500)
        self.assertEqual(st.filters["size"], "7")
        self.assertTrue(st.in_closing)

    def test_mid_and_late_corrections(self):
        st = self._parse("show me XS olive green shirt. no, change that to extra large")
        self.assertEqual(st.filters["category"], "shirts")
        self.assertEqual(st.filters["colour"], "olive")
        self.assertEqual(st.filters["size"], "XL")

        st2 = self._parse("hey, do you have any red, oops, navy bag pack Carrafel brand")
        self.assertEqual(st2.filters["colour"], "navy")
        self.assertEqual(st2.filters["category"], "backpacks")
        self.assertEqual(st2.filters["brand"], "Carrafel")

    def test_hinglish_code_mixed_and_fractions(self):
        st = self._parse("mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?")
        self.assertEqual(st.filters["colour"], "black")
        self.assertEqual(st.filters["brand"], "Urbanyx")
        self.assertEqual(st.filters["category"], "jackets")
        self.assertEqual(st.filters["max_price"], 3500)
        self.assertEqual(st.filters["size"], "M")

        st2 = self._parse("bhaiya, dikhao olive Urbanyx jacket size S dhai hazaar tak chahiye please")
        self.assertEqual(st2.filters["max_price"], 2500)
        self.assertEqual(st2.filters["size"], "S")

    def test_unseen_paraphrases(self):
        st = self._parse("need dark blue trainers by Strydo size nine under rs.2500 for office")
        self.assertEqual(st.filters["category"], "running shoes")
        self.assertEqual(st.filters["size"], "9")
        self.assertEqual(st.filters["max_price"], 2500)

        st2 = self._parse("show me chappal in safed by Urbanyx uk 7")
        self.assertEqual(st2.filters["category"], "sandals")
        self.assertEqual(st2.filters["colour"], "white")
        self.assertEqual(st2.filters["size"], "7")

        st3 = self._parse("show me maroon kurta under 1.5k size extra-large")
        self.assertEqual(st3.filters["category"], "kurtas")
        self.assertEqual(st3.filters["colour"], "maroon")
        self.assertEqual(st3.filters["size"], "XL")
        self.assertEqual(st3.filters["max_price"], 1500)

        st4 = self._parse("need a white tshirt 500rs size M, cancel that, size L")
        self.assertEqual(st4.filters["category"], "t-shirts")
        self.assertEqual(st4.filters["max_price"], 500)
        self.assertEqual(st4.filters["size"], "L")

        st5 = self._parse("show me black Strido sneekers size 9 switch to size 10 for gifting")
        self.assertEqual(st5.filters["brand"], "Strydo")
        self.assertEqual(st5.filters["category"], "sneakers")
        self.assertEqual(st5.filters["size"], "10")
        self.assertTrue(st5.in_closing)

    def test_tunable_max_wasted_searches_budget(self):
        words = "Urbanyx olive green hooded sweatshirt small below one thousand five hundred for office".split()
        for limit in (0, 1, 2):
            tools = Tools()
            agent = Agent(tools, max_wasted_searches=limit)
            agent.start("test-req")
            for w in words:
                agent.observe(w)
            final = agent.finish()
            self.assertEqual(final, "P0678")
            self.assertLessEqual(tools.searches, 1 + limit)

    def test_glued_tokens_and_devanagari(self):
        st = self._parse("black running shoes Strydo uk9 under2k please")
        self.assertEqual(st.filters["category"], "running shoes")
        self.assertEqual(st.filters["size"], "9")
        self.assertEqual(st.filters["max_price"], 2000)

        st2 = self._parse("काला कुर्ता size-L 1500/- तक चाहिए")
        self.assertEqual(st2.filters["colour"], "black")
        self.assertEqual(st2.filters["category"], "kurtas")
        self.assertEqual(st2.filters["size"], "L")
        self.assertEqual(st2.filters["max_price"], 1500)
        self.assertTrue(st2.in_closing)

    def test_tier2_semantic_fallback_and_decision_reason(self):
        tools = Tools()
        agent = Agent(tools)
        agent.start("tier2-test")
        for w in "water-friendly monsoon footwear size 9 black under 1000".split():
            out = agent.observe(w)
            self.assertIn("reason", out)
            self.assertNotIn("commit", out)  # never early-commit on missing Tier-1 category
        fin = agent.finish()
        self.assertEqual(fin, "P0170")
        self.assertTrue(agent.tier2_used)
        self.assertEqual(agent.state.filters["category"], "sandals")

    def test_graceful_fallback_without_minilm_files(self):
        tools = Tools()
        agent = Agent(tools)
        agent.semantic._load_failed = True
        agent.start("no-model")
        for w in "show me black Urbanyx sandals size 9 below 800 for travel".split():
            out = agent.observe(w)
        self.assertIn("reason", out)
        self.assertEqual(agent.finish(), "P0170")
        self.assertFalse(agent.tier2_used)

    def test_explicit_colour_preserved_with_ambiguous_tier2_category(self):
        by_id = {r["product_id"]: r for r in load_catalogue()}

        for text in ("show me red shoes", "show me red footwear"):
            tools = Tools()
            agent = Agent(tools)
            agent.start(f"ambig-{text}")
            for w in text.split():
                agent.observe(w)
            pid = agent.finish()
            self.assertIsNotNone(pid)
            self.assertEqual(by_id[pid]["colour"], "red")
            self.assertEqual(by_id[pid]["category"], "running shoes")
            self.assertEqual(agent.state.filters["category"], "running shoes")
            self.assertTrue(agent.tier2_used)

        # If no inferred category supports explicit colour, drop inferred category before colour
        tools_pink = Tools()
        agent_pink = Agent(tools_pink)
        agent_pink.start("pink-shoes")
        for w in "show me pink shoes".split():
            agent_pink.observe(w)
        pid_pink = agent_pink.finish()
        self.assertIsNotNone(pid_pink)
        self.assertEqual(by_id[pid_pink]["colour"], "pink")
        self.assertIsNone(agent_pink.state.filters["category"])

        # Explicit Tier-1 category still outranks explicit colour when incompatible
        tools_snk = Tools()
        agent_snk = Agent(tools_snk)
        agent_snk.start("red-sneakers")
        for w in "show me red sneakers".split():
            agent_snk.observe(w)
        pid_snk = agent_snk.finish()
        self.assertIsNotNone(pid_snk)
        self.assertEqual(by_id[pid_snk]["category"], "sneakers")

    def test_expanded_numeric_sizes(self):
        self.assertEqual(self._parse("show me red running shoes uk 4").filters["size"], "4")
        self.assertEqual(self._parse("need Pacevo sneakers size 12").filters["size"], "12")
        self.assertEqual(self._parse("show me jeans waist 38").filters["size"], "38")
        self.assertEqual(self._parse("black shirt 42 size").filters["size"], "42")
        self.assertEqual(self._parse("jeans adtees waist chahiye").filters["size"], "38")
        self.assertEqual(self._parse("running shoes uk7.5 under 3000").filters["size"], "7.5")
        self.assertEqual(self._parse("running shoes size 8.5 under 3000").filters["size"], "8.5")

        dyn_nlu = StreamingNLU(
            brands={"Pacevo"},
            categories={"sneakers"},
            colours={"navy"},
            numeric_sizes={"7.5", "29"},
        )
        st = ParseState()
        for w in "navy sneakers 7.5".split():
            dyn_nlu.feed_word(st, w)
        self.assertEqual(st.filters["size"], "7.5")

    def test_min_price_ranges_negations_and_retractions(self):
        # min_price & price ranges
        st = self._parse("show me white kurta above 1000")
        self.assertEqual(st.filters["min_price"], 1000)
        self.assertIsNone(st.filters["max_price"])

        st_rng = self._parse("show me white kurta between 800 and 1200")
        self.assertEqual(st_rng.filters["min_price"], 800)
        self.assertEqual(st_rng.filters["max_price"], 1200)

        st_max = self._parse("show me white kurta no more than 1200")
        self.assertEqual(st_max.filters["max_price"], 1200)
        self.assertIsNone(st_max.filters["min_price"])

        # Agent respects min_price and exclusions at finish()
        by_id = {r["product_id"]: r for r in load_catalogue()}
        tools = Tools()
        agent = Agent(tools)
        agent.start("min-excl")
        for w in "show me white kurta above 800 except Tanaro".split():
            agent.observe(w)
        pid = agent.finish()
        self.assertIsNotNone(pid)
        self.assertEqual(by_id[pid]["category"], "kurtas")
        self.assertEqual(by_id[pid]["colour"], "white")
        self.assertGreaterEqual(by_id[pid]["price"], 800)
        self.assertNotEqual(by_id[pid]["brand"], "Tanaro")

        # Negation clears previously matched colour if negated
        st_neg = self._parse("show me white kurta, not white, blue")
        self.assertEqual(st_neg.filters["colour"], "blue")
        self.assertIn("white", st_neg.excluded["colour"])

        # Slot retractions clear slots cleanly
        st_ret = self._parse("show me red size M kurta under 1000, skip size, any colour, forget budget")
        self.assertEqual(st_ret.filters["category"], "kurtas")
        self.assertIsNone(st_ret.filters["size"])
        self.assertIsNone(st_ret.filters["colour"])
        self.assertIsNone(st_ret.filters["max_price"])

    def test_round2_unseen_schema_and_runtime_catalogue_path(self):
        import csv
        import tempfile
        from pathlib import Path
        import search

        r2_nlu = StreamingNLU(
            brands={"Zyntra"},
            categories={"belts", "accessories"},
            colours={"purple"},
            extra_sizes={"Free Size", "3XL"},
        )
        st = ParseState()
        for w in "show me violet Zyntra belt free size under 900".split():
            r2_nlu.feed_word(st, w)
        self.assertEqual(st.filters["category"], "belts")
        self.assertEqual(st.filters["colour"], "purple")
        self.assertEqual(st.filters["brand"], "Zyntra")
        self.assertEqual(st.filters["size"], "Free Size")
        self.assertEqual(st.filters["max_price"], 900)

        # Ensure runtime change to search.CATALOGUE_PATH is respected when catalogue_path is omitted
        orig_path = search.CATALOGUE_PATH
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_csv = Path(tmpdir) / "catalogue.csv"
            with open(tmp_csv, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(["product_id", "title", "brand", "category", "colour", "size", "price", "description"])
                writer.writerow(["R2001", "Zyntra Leather Belt, Purple", "Zyntra", "belts", "purple", "Free Size", "799", "Leather belt by Zyntra in purple."])
            try:
                search.CATALOGUE_PATH = tmp_csv
                ag = Agent(Tools())
                self.assertIn("belts", ag.nlu.categories)
                self.assertIn("purple", ag.nlu.colours)
                self.assertEqual(ag.nlu.phrase_table[("belt",)], ("category", "belts"))
                self.assertEqual(ag.nlu.phrase_table[("free", "size")], ("size", "Free Size"))
            finally:
                search.CATALOGUE_PATH = orig_path

    def test_one_char_typos_and_transpositions(self):
        self.assertEqual(self._parse("red geans").filters["category"], "jeans")
        self.assertEqual(self._parse("red geans").filters["colour"], "red")
        self.assertEqual(self._parse("blue jaens").filters["category"], "jeans")
        self.assertEqual(self._parse("whiet shert").filters["category"], "shirts")
        self.assertEqual(self._parse("whiet shert").filters["colour"], "white")
        self.assertEqual(self._parse("black jckaet").filters["category"], "jackets")
        self.assertEqual(self._parse("snikers under 3000").filters["category"], "sneakers")
        self.assertEqual(self._parse("pinc kurta").filters["colour"], "pink")
        self.assertIsNone(self._parse("short sleeve tee").filters["size"])
        self.assertEqual(self._parse("short sleeve tee").filters["category"], "t-shirts")
        self.assertEqual(self._parse("kurta except strido").excluded["brand"], {"Strydo"})


if __name__ == "__main__":
    unittest.main()
