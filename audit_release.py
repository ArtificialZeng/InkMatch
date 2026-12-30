"""Recount the follow-up studies from public files, offline and without compilation."""

import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
from files import ROOT
from pocket import weights, REVIEW_GAP
from pocket_eval import excluded_paths
from score import paired

E = ROOT / "evidence"


def check_file(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def hashes():
    for path in [
        ROOT / "SHA256SUMS",
        E / "pocket" / "lock.txt",
        E / "fashion" / "lock.txt",
    ]:
        for line in path.read_text().splitlines():
            if "  " in line:
                digest, name = line.split("  ", 1)
                if digest != check_file(name):
                    raise ValueError("Modified file " + name)


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_pocket(split):
    root = E / "pocket"
    arrays = dict(np.load(root / (split + ".npz")))
    keys = arrays.pop("keys")
    rows = table(root / (split + ".csv"))
    summary = json.loads((root / (split + ".json")).read_text())
    assert len(rows) * 2 == keys.size == len(np.unique(keys))
    y = np.array([int(r["true_index0"]) for r in rows])
    np.testing.assert_array_equal(keys[:, 20:].ravel(), [r["query"] for r in rows])
    refs = keys[np.arange(len(rows)) // 20, y]
    np.testing.assert_array_equal(refs, [r["true_reference"] for r in rows])
    if split == "fresh":
        assert not set(keys.ravel()) & excluded_paths()
    if split != "official":
        assert all(
            r["query"].rsplit("/", 1)[0] == r["true_reference"].rsplit("/", 1)[0]
            for r in rows
        )
    if split != "fresh":
        old = table(E / (split + ".csv"))
        assert all(
            all(
                a[k] == b[k]
                for k in [
                    "true_index0",
                    "alphabet",
                    "query",
                    "true_reference",
                    "ink",
                    "polynomial",
                ]
            )
            for a, b in zip(rows, old, strict=True)
        )
    scores = arrays["pocket"].reshape(-1, 20)
    gap = np.diff(np.sort(scores, axis=1)[:, :2], axis=1).ravel()
    np.testing.assert_allclose(gap, [float(r["pocket_gap"]) for r in rows])
    accept = gap >= REVIEW_GAP
    np.testing.assert_array_equal(~accept, [int(r["review"]) for r in rows])
    correct = {}
    abc = np.array([r["alphabet"] for r in rows])
    for key, a in arrays.items():
        assert a.shape == (len(keys), 20, 20) and np.all(np.isfinite(a))
        pred = a.argmin(2).ravel()
        np.testing.assert_array_equal(pred, [int(r[key]) for r in rows])
        correct[key] = pred == y

    def recount(mask):
        return dict(
            n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in correct.items()}
        )

    for name, mask in [
        ("all", np.ones_like(accept)),
        ("accepted", accept),
        ("review", ~accept),
    ]:
        assert summary[name] == recount(mask)
    assert summary["by_alphabet"] == {a: recount(abc == a) for a in np.unique(abc)}
    assert summary["only_pocket"] == int((correct["pocket"] & ~correct["ink"]).sum())
    assert summary["only_ink"] == int((correct["ink"] & ~correct["pocket"]).sum())
    if split == "official":
        np.testing.assert_array_equal(correct["pocket"], correct["portable"])
        assert (
            summary["port_disagreements"] == summary["port_review_disagreements"] == 0
        )
        other = np.array([int(r["cnn"]) for r in old]) == y
        print(
            "Pocket vs Weng CNN (reused benchmark, exploratory)",
            paired(correct["pocket"], other, abc),
        )
    print(split, summary["all"], summary["accepted"])


def check_fashion():
    f = E / "fashion"
    rows = table(f / "test.csv")
    assert len(rows) == 10000
    np.testing.assert_array_equal(
        [int(r["image_index0"]) for r in rows], np.arange(len(rows))
    )
    y = np.array([int(r["true"]) for r in rows])
    np.testing.assert_array_equal(np.bincount(y), np.full(10, 1000))
    p = {k: np.array([int(r[k]) for r in rows]) for k in ("kernel", "cnn", "fisher")}
    scores = np.load(f / "scores.npy")
    assert scores.shape == (10000, 10) and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores.argmax(1), p["kernel"])
    info = json.loads((f / "summary.json").read_text())
    assert info["n"] == len(y)
    for k, v in p.items():
        assert info["hits"][k] == int((y == v).sum())
        for i in range(10):
            assert info["by_class"][str(i)][k] == int(((y == v) & (y == i)).sum())
    assert info["hits"]["cnn"] == 9477 and info["hits"]["fisher"] == 9361
    print("Fashion-MNIST", info["hits"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Disable Python -O for verification")
    hashes()
    assert weights().size == 16
    assert (ROOT / "pocket.i4").read_bytes().hex() == json.loads(
        (E / "pocket_dev.json").read_text()
    )["packed_hex"]
    for split in ["official", "expanded", "fresh"]:
        check_pocket(split)
    check_fashion()
