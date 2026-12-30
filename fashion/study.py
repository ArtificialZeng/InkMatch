"""Full kernel ridge for Fashion-MNIST. Train prediction and scoring are separate."""

from pathlib import Path
import time, sys, gzip, struct
import numpy as np
from inputs import get
from engine import solve
from describe import transform, reflect

WEIGHTS = (0.30, 0.10, 0.35, 0.25)
POWERS = (4, 6, 6, 12)
REG = 0.10
FLIP = True


def read(prefix, labels=False):
    fname = prefix + ("-labels-idx1" if labels else "-images-idx3") + "-ubyte.gz"
    with gzip.open(get(fname)) as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != (2049 if labels else 2051) or n != (
            60000 if prefix == "train" else 10000
        ):
            raise ValueError("Bad IDX header")
        if not labels and struct.unpack(">II", f.read(8)) != (28, 28):
            raise ValueError("Bad size")
        return (
            np.frombuffer(f.read(), "u1").reshape(n)
            if labels
            else np.frombuffer(f.read(), "u1").reshape(n, 28, 28)
        )


def extract(x):
    result = None
    for i in range(0, len(x), 256):
        data = transform(x[i : i + 256])
        if result is None:
            result = [np.empty((len(x), p.shape[1]), "f") for p in data]
        for r, p in zip(result, data):
            r[i : i + len(p)] = p
    return result


def kernel(q, g, weights=WEIGHTS, powers=POWERS, flip=FLIP):
    # Use the mean over the reflection group, up to a factor of two.
    result = np.zeros((len(q[0]), len(g[0])), "f")
    for i, (a, b, w, p) in enumerate(zip(q, g, weights, powers)):
        for v in [a, reflect(a, i)] if flip else [a]:
            u = v @ b.T
            np.power(u, p, out=u)
            u *= w
            result += u
            del u
    return result


def train(x, y, tile=1536):
    n = len(y)
    gram = np.empty((n, n), dtype="f")
    # Cholesky consumes only the lower triangle in C layout.
    for start in range(0, n, tile):
        end = min(n, start + tile)
        gram[start:end, :end] = kernel([p[start:end] for p in x], [p[:end] for p in x])
        print("kernel", end, n, round(time.perf_counter() - T, 1), flush=True)
    gram.flat[:: n + 1] += REG
    b = solve(gram, np.eye(10, dtype="f")[y] - 0.1)
    return b


def predict(query, train, alpha):
    return np.concatenate(
        [
            kernel([p[i : i + 512] for p in query], train) @ alpha
            for i in range(0, len(query[0]), 512)
        ]
    )


def run(out):
    out.mkdir(parents=True, exist_ok=True)
    y = read("train", True)
    data = extract(read("train"))
    print("extracted", time.perf_counter() - T, flush=True)
    b = train(data, y)
    np.save(out / "alpha.npy", b)
    print("solved", time.perf_counter() - T, flush=True)
    p = predict(extract(read("t10k")), data, b)
    np.save(out / "scores.npy", p)
    print("predicted", p.shape, time.perf_counter() - T, flush=True)


T = time.perf_counter()
if __name__ == "__main__":
    run(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("rerun/fashion"))
