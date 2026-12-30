"""Offline audit with optional rerun on all 400 queries after permuting both axes."""

import argparse, csv, json, hashlib, time
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from files import ROOT, sha


def audit():
    e = ROOT / "evidence"
    for line in (e / "selection.sha256").read_text().splitlines():
        h, path = line.split("  ")
        assert h == sha(ROOT / path), path
    assert (ROOT / "metric.f32").stat().st_size == 544
    for split in ["official", "expanded"]:
        stats = json.loads((e / (split + ".json")).read_text())
        with (e / (split + ".csv")).open() as f:
            rows = list(csv.DictReader(f))
        data = np.load(e / (split + ".npz"))
        assert stats["n"] == len(rows) == data["cost"].shape[0] * 20
        y = np.array([int(r["true_index0"]) for r in rows])
        keys = data["keys"]
        assert len(np.unique(keys)) == keys.size
        np.testing.assert_array_equal([r["query"] for r in rows], keys[:, 20:].ravel())
        for i, r in enumerate(rows):
            assert r["true_reference"] == keys[i // 20, y[i]]
        for mode, suffix in [("single", ""), ("assignment", "_assignment")]:
            for k, hits in stats[mode]["hits"].items():
                p = np.array([int(r[k + suffix]) for r in rows])
                assert (p == y).sum() == hits
                if k in ("cnn", "fisher"):
                    continue
                c = data["cost" if k == "ink" else k]
                pred = (
                    c.argmin(2)
                    if not suffix
                    else np.stack([linear_sum_assignment(m)[1] for m in c])
                )
                np.testing.assert_array_equal(pred.ravel(), p)
        print(split, stats["single"]["hits"])
    print(
        "Offline audit OK. For original baseline arrays run score.py with the source archives."
    )


def permute():
    from predict import official
    from trials import compare
    from inkmatch import score, weights

    images = np.stack(official()[1])
    rng = np.random.default_rng(479111)
    g, q = [np.stack([rng.permutation(20) for _ in images]) for _ in range(2)]
    ii = np.arange(20)
    scrambled = images[ii[:, None], np.c_[g, q + 20]]
    raw, ctx = compare(scrambled)
    d = score(raw, ctx, weights())
    orig = np.load(ROOT / "evidence" / "official.npz")["cost"]
    restored = d[ii[:, None, None], q.argsort(1)[:, :, None], g.argsort(1)[:, None, :]]
    np.testing.assert_array_equal(restored.argmin(2), orig.argmin(2))
    print(
        "Shuffled gallery and query order, 400/400 decisions identical. Max absolute cost change",
        abs(orig - restored).max(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--permutation", action="store_true")
    p.add_argument("--permutation-only", action="store_true")
    a = p.parse_args()
    if not a.permutation_only:
        audit()
    if a.permutation or a.permutation_only:
        permute()
