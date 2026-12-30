"""Recreate the six development trials for the reflection-invariant family."""

from study import read, extract, kernel, solve
import numpy as np

CONFIG = [
    ((0.4, 0.2, 0.2, 0.2), (8, 10, 10, 20), 0.05),
    ((0.45, 0.15, 0.25, 0.15), (6, 8, 8, 16), 0.025),
    ((0.4, 0.2, 0.2, 0.2), (4, 5, 6, 11), 0.06),
    ((0.3, 0.1, 0.35, 0.25), (4, 6, 6, 12), 0.015),
    ((0.3, 0.1, 0.35, 0.25), (4, 6, 6, 12), 0.10),
    ((0.5, 0.2, 0.15, 0.15), (4, 5, 4, 8), 0.03),
]
if __name__ == "__main__":
    ids = np.random.default_rng(34119).permutation(60000)[:12000]
    x = extract(read("train")[ids])
    y = read("train", True)[ids]
    n = 9000
    b = np.eye(10, dtype="f")[y[:n]] - 0.1
    for weights, powers, r in CONFIG:
        k = kernel(x, [a[:n] for a in x], weights, powers)
        k[:n].flat[:: n + 1] += r
        alpha = solve(k[:n], b)
        print(
            weights,
            powers,
            r,
            int(((k[n:] @ alpha).argmax(1) == y[n:]).sum()),
            flush=True,
        )
        del k
