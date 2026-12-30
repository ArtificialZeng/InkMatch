import unittest
from pathlib import Path
import json
import numpy as np
import cv2
from pocket import Pocket, weights, unpack
from fit_pocket import pack
from recognize import recognize

EXAMPLE = Path(__file__).resolve().parents[1] / "example"


class TestPocket(unittest.TestCase):
    def test_serialization(self):
        for w in [np.arange(-7, 9).clip(-7, 7), weights()]:
            self.assertEqual(len(pack(w)), 8)
            np.testing.assert_array_equal(w, unpack(pack(w)))
        with self.assertRaises(ValueError):
            unpack(b"")
        with self.assertRaises(ValueError):
            pack(np.full(16, 8))

    def test_review_on_tie(self):
        sample = cv2.imread(str(EXAMPLE / "bow.png"), 0)
        tie = Pocket([sample, sample], ["a", "b"]).predict(sample)
        self.assertTrue(tie["review"])
        self.assertEqual(tie["gap"], 0)
        with self.assertRaises(ValueError):
            Pocket([sample, sample], ["a", "a"])

    def test_batch(self):
        q = json.loads((EXAMPLE / "pocket.json").read_text())
        r = recognize(q, EXAMPLE)["results"]
        self.assertEqual([x["label"] for x in r], ["gate", "diamond"])
        q["gallery"] = dict(reversed(list(q["gallery"].items())))
        q["queries"].reverse()
        s = recognize(q, EXAMPLE)["results"]
        for a, b in zip(r, reversed(s)):
            self.assertEqual(a["label"], b["label"])
            self.assertAlmostEqual(a["gap"], b["gap"], places=6)
        q["model"] = "lite"
        self.assertEqual(recognize(q, EXAMPLE)["results"][1]["label"], "gate")
        with self.assertRaises(ValueError):
            recognize(dict(q, query="xxx"), EXAMPLE)
        with self.assertRaises(ValueError):
            recognize(dict(q, model="bad"), EXAMPLE)
