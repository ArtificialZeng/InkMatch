"""Offline functional tests. Run from the repository root after building."""

from pathlib import Path
import unittest
import cv2
import numpy as np
from ink_lite import describe, classify
from inkmatch import Gallery, distances, encode, weights


class TestInk(unittest.TestCase):
    def setUp(self):
        self.names = ["diamond", "gate", "bow"]

        def load(name):
            path = Path(__file__).resolve().parents[1] / "example" / (name + ".png")
            return cv2.imread(str(path), 0)

        self.g = [load(name) for name in self.names]
        self.q = load("query")

    def test_shape(self):
        self.assertEqual(len(weights()), 136)
        self.assertEqual(encode(self.q).shape, (88, 78))
        with self.assertRaises(ValueError):
            encode(np.full((80, 80), 255, "u1"))
        with self.assertRaises(ValueError):
            describe(np.zeros((80, 80), "u1"))

    def test_backend(self):
        a = np.stack([encode(x) for x in self.g])[None]
        q = encode(self.q)[None, None]
        self.assertEqual(distances(q, a).shape, (1, 1, 3, 68))
        _, cost = classify(self.q, [describe(x) for x in self.g])
        np.testing.assert_allclose(cost, distances(q, a)[0, 0, :, 56], atol=1e-6)

    def test_independent_query(self):
        for g, labels in [(self.g, self.names), (self.g[::-1], self.names[::-1])]:
            gal = Gallery(g, labels)
            self.assertEqual(gal.rank(self.q)[0]["label"], "gate")
            for x, key in zip(g, labels):
                self.assertEqual(gal.rank(x)[0]["label"], key)
            self.assertEqual(gal.rank(self.q)[0]["label"], "gate")
        with self.assertRaises(ValueError):
            Gallery(self.g, ["x", "x", "z"])


if __name__ == "__main__":
    unittest.main()
