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


if __name__ == "__main__":
    unittest.main()
