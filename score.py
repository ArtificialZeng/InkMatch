"""Independent answer-key checks, archived baselines and paired comparisons."""

from pathlib import Path
from zipfile import ZipFile
import argparse, csv, json
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from files import get
from predict import pixels


def reference(keys):
    support = keys[:, :20].ravel()
    queries = keys[:, 20:].ravel()
    l = np.load(get("labels.npz"))
    c = np.load(get("cnn.npz"))
    f = np.load(get("pred.npz"))
    for ids in [c["ids"], f["ids"], l["omni_id"]]:
        np.testing.assert_array_equal(queries, ids)
    np.testing.assert_array_equal(support, f["support"])
    with ZipFile(get("episodes.zip")) as z:
        lookup = dict(
            row.split()
            for i in range(1, 21)
            for row in z.read(f"run{i:02d}/class_labels.txt").decode().splitlines()
            if row.strip()
        )
    assert len(lookup) == 400
    y = np.array(
        [list(keys[i // 20, :20]).index(lookup[q]) for i, q in enumerate(queries)]
    )
    np.testing.assert_array_equal(y, l["omni_trial_class"])
    bank = pixels("omni_eval.zip")
    imgs = pixels("episodes.zip")
    name = {v: k for k, v in bank.items()}
    origin = {k: name[v] for k, v in imgs.items()}
    for q in queries:
        assert origin[q].rsplit("/", 1)[0] == origin[lookup[q]].rsplit("/", 1)[0]
    alpha = np.array([origin[q].split("/")[1] for q in queries])
    assert np.array_equal(
        alpha[:, None] == alpha, l["omni_alphabet"][:, None] == l["omni_alphabet"]
    )
    return (
        y.reshape(-1, 20),
        alpha.reshape(-1, 20),
        dict(cnn=-c["scores"], fisher=-f["whole_supervised"]),
    )


def extra_reference(keys):
    assert len(np.unique(keys)) == 6400
    rows = [[k.rsplit("/", 1)[0] for k in row] for row in keys]
    y = np.array([[row[:20].index(q) for q in row[20:]] for row in rows])
    abc = np.array([[k.split("/")[1] for k in row[20:]] for row in rows])
    return y, abc, {}


def paired(a, b, groups):
    diff = a.astype(int) - b.astype(int)
    names = np.unique(groups)
    n = len(names)
    net = np.array([diff[groups == g].sum() for g in names])
    size = np.array([(groups == g).sum() for g in names])
    rng = np.random.default_rng(3812)
    j = rng.integers(n, size=(50000, n))
    boot = net[j].sum(1) * 100 / size[j].sum(1)
    totals = np.array([0])
    for v in net:
        totals = np.r_[totals - v, totals + v]
    p = np.mean(abs(totals) >= abs(net.sum()))
    wins, losses = int((diff > 0).sum()), int((diff < 0).sum())
    return dict(
        gain_pp=float(diff.mean() * 100),
        only_ink=wins,
        only_other=losses,
        group_bootstrap_95_pp=np.percentile(boot, [2.5, 97.5]).tolist(),
        group_sign_flip_p=float(p),
        groups=n,
        mcnemar_exact_unclustered_p=(
            float(binomtest(wins, wins + losses).pvalue) if wins + losses else 1.0
        ),
    )


def judge(path, split):
    data = dict(np.load(path / (split + ".npz")))
    keys = data.pop("keys")
    y, abc, other = reference(keys) if split == "official" else extra_reference(keys)
    assert np.all(np.sort(y, axis=1) == np.arange(20))
    assert np.all(abc == abc[:, :1])
    costs = {"ink": data.pop("cost"), **data, **other}
    predicted = {k: d.argmin(2) for k, d in costs.items()}
    assigned = {
        k: np.stack([linear_sum_assignment(r)[1] for r in d]) for k, d in costs.items()
    }
    result = dict(n=y.size, episodes=len(y))
    for mode, pp in [("single", predicted), ("assignment", assigned)]:
        hits = {k: v == y for k, v in pp.items()}
        result[mode] = dict(
            hits={k: int(v.sum()) for k, v in hits.items()},
            by_alphabet={
                g: {
                    "n": int((abc == g).sum()),
                    **{k: int(v[abc == g].sum()) for k, v in hits.items()},
                }
                for g in np.unique(abc)
            },
            paired={k: paired(hits["ink"], hits[k], abc) for k in other},
        )
    if split == "official":
        assert (
            result["single"]["hits"]["cnn"] == 373
            and result["single"]["hits"]["fisher"] == 360
        )
    margin = np.sort(costs["ink"], axis=2)
    with (path / (split + ".csv")).open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "episode",
                "alphabet",
                "query",
                "true_index0",
                "true_reference",
                *predicted,
                *[k + "_assignment" for k in assigned],
                "gap",
            ]
        )
        for i, j in np.ndindex(y.shape):
            writer.writerow(
                [
                    i + 1,
                    abc[i, j],
                    keys[i, j + 20],
                    y[i, j],
                    keys[i, y[i, j]],
                    *[z[i, j] for z in predicted.values()],
                    *[z[i, j] for z in assigned.values()],
                    margin[i, j, 1] - margin[i, j, 0],
                ]
            )
    (path / (split + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    for mode in ("single", "assignment"):
        print(split, mode, result[mode]["hits"], result[mode]["paired"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("rerun"))
    p.add_argument("split", choices=["official", "expanded"])
    a = p.parse_args()
    judge(a.out, a.split)
