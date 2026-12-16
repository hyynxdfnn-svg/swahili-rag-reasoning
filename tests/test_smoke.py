# -*- coding: utf-8 -*-
"""冒烟测试：python -m unittest discover -s tests -v"""
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.calibration import LogisticCalibrator, expected_calibration_error
from src.pipeline import SwahiliRAG


class TestSwahiliRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rag = SwahiliRAG()

    def test_kg_stats(self):
        st = self.rag.kg.stats()
        self.assertEqual(st["entities"], 46)
        self.assertEqual(st["triples"], 102)
        self.assertEqual(st["types"]["crop"], 8)

    def test_entity_linking_and_intent(self):
        a = self.rag.analyze("Nifanyeje ili kutatua tatizo la ukame kwenye kilimo cha mahindi?")
        ids = [x["entity"] for x in a["links"]]
        self.assertIn("mahindi", ids)
        self.assertIn("ukame", ids)
        self.assertEqual(a["intent"]["target_type"], "practice")
        self.assertEqual(a["seed"], "mahindi")

    def test_soil_intent_with_inahitajika(self):
        a = self.rag.analyze("Ni aina gani ya udongo inahitajika kwa ajili ya kilimo cha mpunga?")
        self.assertEqual(a["intent"]["target_type"], "soil")

    def test_paraphrase_linking(self):
        a = self.rag.analyze("Kwa tatizo la ukosefu wa mvua kwenye kilimo cha muhindi, nifanyeje?")
        ids = [x["entity"] for x in a["links"]]
        self.assertIn("ukame", ids)
        self.assertIn("mahindi", ids)

    def test_full_answers(self):
        cases = {
            "Nifanyeje ili kutatua tatizo la ukame kwenye kilimo cha mahindi?": {"umwagiliaji", "matandazo", "kuhifadhi_maji"},
            "Mbinu ya umwagiliaji ina faida gani?": {"mavuno_mengi", "upinzani_dhidi_ya_ukame"},
            "Udongo upi unafaa kwa kilimo cha kahawa?": {"udongo_wa_asidi", "udongo_wenye_rutuba"},
        }
        for q, gold in cases.items():
            r = self.rag.answer(q, "full")
            self.assertIn(r["answer"], gold, q)
            self.assertGreater(r["confidence"], 0.5, q)
            self.assertTrue(r["best_path"] is not None, q)

    def test_all_methods_run(self):
        q = "Kwa tatizo la ukame kwenye kilimo cha mahindi, mbinu mwafaka inahitaji rasilimali gani?"
        for method in ["bm25_rag", "astar", "mcts", "hybrid", "full"]:
            r = self.rag.answer(q, method)
            self.assertIn("latency_ms", r)
            self.assertGreaterEqual(r["confidence"], 0.0)
            self.assertLessEqual(r["confidence"], 1.0)
            if method != "bm25_rag":
                self.assertIn(r["answer"], {"maji", "kazi", "pesa", "majani", "mbegu"})

    def test_ece(self):
        self.assertEqual(expected_calibration_error([], []), 0.0)
        e = expected_calibration_error([0.9, 0.9], [1, 1])
        self.assertLess(e, 0.2)

    def test_calibrator_roundtrip(self):
        d = self.rag.calibrator.to_dict()
        c2 = LogisticCalibrator.from_dict(d)
        self.assertEqual(len(c2.w), 15)


if __name__ == "__main__":
    unittest.main()
