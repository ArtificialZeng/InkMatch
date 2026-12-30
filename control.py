"""Exploratory follow-up. For each fixed original 20-class set, hold new queries
constant and compare the two original galleries against fresh examples."""

import csv, json, argparse
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from predict import pixels
from trials import compare, decode
from inkmatch import score, weights
from files import ROOT, get


def run(out):
    bank = pixels("omni_eval.zip")
    src = {v: k for k, v in bank.items()}
    fixed = {k: src[v] for k, v in pixels("episodes.zip").items()}
    menus = defaultdict(list)
    for i in range(1, 21):
        group = [fixed[f"run{i:02d}/training/class{j:02d}.png"] for j in range(1, 21)]
        menus[group[0].split("/")[1]].append({k.rsplit("/", 1)[0]: k for k in group})
    rng = np.random.default_rng(66071)
    other = defaultdict(list)
    for k in sorted(set(bank) - set(fixed.values())):
        other[k.rsplit("/", 1)[0]].append(k)
    keys = []
    targets = []
    for a, gs in menus.items():
        assert len(gs) == 2 and set(gs[0]) == set(gs[1])
        chars = sorted(gs[0])
        draws = np.stack([rng.permutation(other[k]) for k in chars])
        assert draws.shape == (20, 16)
        for t in range(8):
            y = rng.permutation(20)
            q = draws[y, t * 2 + 1]
            for gallery in [[gs[t % 2][k] for k in chars], draws[:, t * 2]]:
                keys.append([*gallery, *q])
                targets.append(y)
    assert len(np.unique(np.stack(keys)[1::2])) == 3200
    with ZipFile(get("omni_eval.zip")) as z:
        images = [np.stack([decode(z, k) for k in row]) for row in keys]
    raw, ctx = compare(images)
    y = np.stack(targets)
    result = {}
    methods = {
        "ink": score(raw, ctx, weights()).argmin(2),
        "lite": raw[..., 56].argmin(2),
    }
    for m, p in methods.items():
        o, n = (p == y)[::2], (p == y)[1::2]
        result[m] = dict(
            n=int(o.size),
            original_gallery=int(o.sum()),
            fresh_gallery=int(n.sum()),
            only_original=int((o & ~n).sum()),
            only_fresh=int((n & ~o).sum()),
        )
    out.mkdir(exist_ok=True, parents=True)
    with (out / "control.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "gallery", "query", "true_ref", "ink_ref", "lite_ref"])
        for i, j in np.ndindex(y.shape):
            row = keys[i]
            w.writerow(
                [
                    i // 2 + 1,
                    ["original", "fresh"][i % 2],
                    row[20 + j],
                    row[y[i, j]],
                    row[methods["ink"][i, j]],
                    row[methods["lite"][i, j]],
                ]
            )
    (out / "control.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("rerun"))
    run(p.parse_args().out)
