"""Recount exact image overlaps. Compute paired descriptive intervals and tests."""

import csv, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from study import read


def compare(hit, other, labels):
    # Stratify by true class. The standard error assumes independent images in each class.
    d = hit.astype(float) - other.astype(float)
    se = sum(
        len(g) * np.var(g, ddof=1) for g in [d[labels == j] for j in range(10)]
    ) ** 0.5 / len(d)
    w = int((d > 0).sum())
    l = int((d < 0).sum())
    return dict(
        net=w - l,
        both_correct=int((hit & other).sum()),
        both_wrong=int((~hit & ~other).sum()),
        only_kernel=w,
        only_other=l,
        gain_pp=100 * float(d.mean()),
        paired_normal95_pp=(100 * (d.mean() + np.array([-1.96, 1.96]) * se)).tolist(),
        mcnemar_p=float(binomtest(w, w + l).pvalue),
    )


def audit(path):
    train = read("train")
    test = read("t10k")
    train_set = {im.tobytes() for im in train}
    same = np.array([im.tobytes() in train_set for im in test])
    flip = np.array([im[:, ::-1].tobytes() in train_set for im in test])
    with (path / "test.csv").open() as f:
        rows = list(csv.DictReader(f))
    y = read("t10k", True)
    np.testing.assert_array_equal(y, [int(r["true"]) for r in rows])
    good = {
        k: np.array([int(r[k]) for r in rows]) == y for k in ("kernel", "cnn", "fisher")
    }
    mask = ~(same | flip)
    result = dict(
        unique_train=len(train_set),
        unique_test=len({im.tobytes() for im in test}),
        same_rows=int(same.sum()),
        flipped_rows=int(flip.sum()),
        excluding_both=dict(
            n=int(mask.sum()), **{k: int(v[mask].sum()) for k, v in good.items()}
        ),
        cnn=compare(good["kernel"], good["cnn"], y),
        fisher=compare(good["kernel"], good["fisher"], y),
    )
    (path / "paired.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    audit(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rerun/fashion"))
