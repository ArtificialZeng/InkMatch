"""Fit a linear discriminant in two direct solves on background alphabets only."""

import argparse
import numpy as np
import json, time
from files import get, sha
from trials import episodes, compare
from inkmatch import features
from pathlib import Path


def solve(pos, neg):
    cov = np.cov(pos.T) + np.cov(neg.T)
    v = cov + 0.1 * np.diag(cov.diagonal() + 1e-9)
    return np.linalg.solve(v, neg.mean(0) - pos.mean(0))


def learn(x, y):
    hit = np.eye(x.shape[2], dtype=bool)[y]
    first = solve(x[hit], x[~hit])
    nearest = np.argsort(np.where(hit, np.inf, x @ first), axis=2)[:, :, :3]
    hard = np.take_along_axis(x, nearest[..., None], axis=2)
    return solve(x[hit], hard.reshape(-1, x.shape[-1]))


def main(out):
    start = time.perf_counter()
    ds = list(episodes(get("omni_background.zip"), 9, 3391))
    abc, _, names, images, y = zip(*ds)
    y = np.stack(y)
    assert len(np.unique(names)) == len(ds) * 40
    raw, ctx = compare(images)
    x = features(raw, ctx)
    w = learn(x, y)
    out.mkdir(parents=True, exist_ok=True)
    w.astype("<f4").tofile(out / "metric.f32")
    group, idx = np.unique(abc, return_inverse=True)
    guesses = {
        "position": raw[..., 11].argmin(2),
        "direction": raw[..., 14].argmin(2),
        "smooth": raw[..., 41].argmin(2),
        "polynomial": raw[..., 56].argmin(2),
    }
    for key, z in [("without_context", x[:, :, :, :68]), ("complete", x)]:
        pred = np.empty_like(y)
        for i in range(5):
            te = idx % 5 == i
            pred[te] = (z[te] @ learn(z[~te], y[~te])).argmin(2)
        guesses[key] = pred
    stats = dict(
        episodes=len(ds),
        n=y.size,
        unique_files=len(np.unique(names)),
        sha256=sha(out / "metric.f32"),
        hits={k: int((v == y).sum()) for k, v in guesses.items()},
        alphabet_hits={
            a: int((guesses["complete"][idx == i] == y[idx == i]).sum())
            for i, a in enumerate(group)
        },
    )
    print(stats, "seconds", time.perf_counter() - start)
    (out / "development.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("refit"))
    main(parser.parse_args().out)
