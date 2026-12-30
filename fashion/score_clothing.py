"""Match every source ID, recount two archived baselines and score fixed predictions."""

from pathlib import Path
import csv, json, sys
import numpy as np
from inputs import get
from study import read


def summarize(y, guesses):
    correct = {k: v == y for k, v in guesses.items()}
    a = correct["kernel"]
    paired = {}
    for k in ("cnn", "fisher"):
        b = correct[k]
        paired[k] = dict(
            only_kernel=int((a & ~b).sum()), only_other=int((~a & b).sum())
        )
    return dict(
        n=len(y),
        hits={k: int(v.sum()) for k, v in correct.items()},
        paired=paired,
        by_class={
            str(i): {k: int(v[y == i].sum()) for k, v in correct.items()}
            for i in range(10)
        },
    )


def evaluate(out):
    p = np.load(out / "scores.npy")
    assert p.shape == (10000, 10) and np.isfinite(p).all()
    y = read("t10k", True)
    ids = np.arange(len(y)).astype(str)
    with np.load(get("labels.npz")) as labels:
        np.testing.assert_array_equal(y, labels["fashion_y"])
        np.testing.assert_array_equal(ids, labels["fashion_id"])
    guesses = {"kernel": p.argmax(1)}
    for name, base, key in [
        ("cnn", "cnn", "scores"),
        ("fisher", "clothes", "whole_hard3"),
    ]:
        with np.load(get("fashion_" + base + ".npz")) as pred:
            np.testing.assert_array_equal(ids, pred["ids"])
            assert pred[key].shape == (len(y), 10)
            guesses[name] = pred[key].argmax(1)
    info = summarize(y, guesses)
    assert info["hits"]["cnn"] == 9477 and info["hits"]["fisher"] == 9361
    with (out / "test.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["image_index0", "true", "kernel", "cnn", "fisher"])
        w.writerows(zip(ids, y, *guesses.values()))
    (out / "summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rerun/fashion"))
