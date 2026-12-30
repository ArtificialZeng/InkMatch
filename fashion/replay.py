"""Re-evaluate all test scores and a deterministic subset of training equations.

This path deliberately sums each block's predictions separately. It reuses the
feature extractor and the trained coefficients. It never refits on test images.
"""

import json, sys
from pathlib import Path
import numpy as np
from study import extract, read, reflect, REG, WEIGHTS, POWERS


def replay(q, train, alpha):
    # Reverse the reflection instead of flipping each query. Also change tile sizes.
    pred = np.zeros((len(q[0]), 10), dtype=np.float64)
    for i, (a, b, p, w) in enumerate(zip(q, train, POWERS, WEIGHTS)):
        for ref in (b, reflect(b, i)):
            for k in range(0, len(a), 337):
                block = a[k : k + 337] @ ref.T
                np.power(block, p, out=block)
                pred[k : k + 337] += w * (block @ alpha)
        print("replayed feature block", i, flush=True)
    return pred


def main(out):
    base = Path(__file__).resolve().parents[1] / "evidence" / "fashion"
    alpha = np.load(base / "alpha.npy")
    train = extract(read("train"))
    ids = np.random.default_rng(98172).choice(60000, 256, replace=False)
    subset = [x[ids] for x in train]
    target = np.eye(10)[read("train", True)[ids]] - 0.1
    residual = replay(subset, train, alpha) + REG * alpha[ids] - target
    test = replay(extract(read("t10k")), train, alpha)
    reference = np.load(base / "scores.npy")
    diff = abs(test - reference)
    out.mkdir(exist_ok=True, parents=True)
    stats = dict(
        n=len(test),
        train_equations_sampled=256,
        train_max_abs_residual=float(abs(residual).max()),
        train_rms_residual=float(np.sqrt(np.mean(residual**2))),
        max_abs_score_diff=float(diff.max()),
        mean_abs_score_diff=float(diff.mean()),
        changed_decisions=np.where(test.argmax(1) != reference.argmax(1))[0].tolist(),
        hits=int((test.argmax(1) == read("t10k", True)).sum()),
    )
    print(stats)
    (out / "replay.json").write_text(json.dumps(stats, indent=2) + "\n")
    np.save(out / "replay.npy", test)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rerun/fashion"))
