import sys, unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fashion"))
from describe import reflect
from study import extract, kernel, train, predict, REG, WEIGHTS, POWERS
from engine import solve


class TestFashion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.x = np.random.default_rng(37).integers(0, 256, (39, 28, 28), dtype=np.uint8)
        cls.x[-1] = 0
        cls.f = extract(cls.x)

    def test_reflection(self):
        mirrored = extract(self.x[:, :, ::-1].copy())
        for i, p in enumerate(self.f):
            a = reflect(p, i)
            np.testing.assert_array_equal(p, reflect(a, i))
            np.testing.assert_allclose(mirrored[i], a, atol=2e-4)

    def test_gram(self):
        m = kernel(self.f, self.f)
        np.testing.assert_allclose(m, m.T, atol=1e-5)
        self.assertGreater(np.linalg.eigvalsh(m.astype(float)).min(), -1e-5)
        mirror = [reflect(f, i) for i, f in enumerate(self.f)]

        def reference(x):
            blocks = []
            for i, (r, v, w, p) in enumerate(zip(x, self.f, WEIGHTS, POWERS)):
                a, b = r.astype(float), v.astype(float)
                blocks.append(w * ((a @ b.T) ** p + (reflect(a, i) @ b.T) ** p))
            return sum(blocks)

        expected = reference(self.f)
        np.testing.assert_allclose(expected, reference(mirror), rtol=1e-12, atol=1e-12)
        # Float32 dot products add thousands of terms, then raise to powers up to 12.
        for trial in (m, kernel(mirror, self.f)):
            np.testing.assert_allclose(expected, trial, atol=5e-5)

    def test_solver_and_tiles(self):
        y = np.arange(len(self.x)) % 10
        target = np.eye(10)[y] - 0.1
        m = kernel(self.f, self.f)
        alpha = train(self.f, y, tile=13)
        pred = predict(self.f, self.f, alpha)
        np.testing.assert_allclose(pred + REG * alpha, target, atol=1e-4)
        # Isolate the solver from BLAS order changes between large and small tiles.
        a = np.tril(m) + np.tril(m, -1).T + REG * np.eye(len(m))
        right = solve(a.astype("f"), target)
        exact = np.linalg.solve(a, target)
        self.assertLess(np.linalg.norm(right - exact) / np.linalg.norm(exact), 1e-5)
        self.assertLess(np.linalg.norm(alpha - exact) / np.linalg.norm(exact), 1e-4)
        with self.assertRaises(ValueError):
            solve(m.astype(float), target)
