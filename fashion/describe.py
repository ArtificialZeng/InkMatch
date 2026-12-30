"""Fixed patch statistics for 28x28 grayscale clothing images."""

from functools import lru_cache
import numpy as np


def unit(x):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + 1e-9)


@lru_cache(None)
def pooler(width, count):
    x = np.arange(width, dtype="f")
    centers = (np.arange(count, dtype="f") + 0.5) * width / count - 0.5
    filt = np.maximum(1 - np.abs(centers[:, None] - x) * count / width, 0)
    return filt / filt.sum(1, keepdims=True)


def pool(x, n):
    h = pooler(x.shape[-1], n)
    return h @ x @ h.T


def edges(x, k=1):
    # Oriented finite differences with mild smoothing in the orthogonal direction.
    h = np.pad(x, ((0, 0), (k, k), (k, k)))
    dx = h[:, :, 2 * k :] - h[:, :, : -2 * k]
    dy = h[:, 2 * k :, :] - h[:, : -2 * k, :]
    return (
        (dx[:, : -2 * k] + dx[:, 2 * k :] + 2 * dx[:, k:-k]) * 0.25,
        (dy[:, :, : -2 * k] + dy[:, :, 2 * k :] + 2 * dy[:, :, k:-k]) * 0.25,
    )


def hog(x, n, k=1, bins=12):
    dx, dy = edges(x, k)
    mag = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx) * (bins / (2 * np.pi))
    out = []
    for j in range(-bins // 2, bins // 2):
        dist = np.abs(ang - j)
        v = np.maximum(1 - np.minimum(dist, bins - dist), 0) * mag
        out.append(pool(v, n))
    hist = np.stack(out, 1)
    unsigned = hist[:, : bins // 2] + hist[:, bins // 2 :]
    total = np.sum(hist, axis=1, keepdims=True)
    f = np.concatenate([hist, unsigned, total * 0.35], 1)
    return np.sqrt(f / (0.045 + total))


def contrast(x, n):
    h = np.pad(x, ((0, 0), (2, 2), (2, 2)))

    def translate(dy, dx):
        return h[:, 2 + dy : 30 + dy, 2 + dx : 30 + dx]

    values = []
    for dy, dx in [(1, 0), (0, 1), (1, 1), (1, -1), (2, 0), (0, 2), (2, 2), (2, -2)]:
        d = x * 2 - translate(dy, dx) - translate(-dy, -dx)
        values.extend([pool(np.maximum(d, 0), n), pool(np.maximum(-d, 0), n)])
    return np.sqrt(np.stack(values, 1) + 0.001)


def pixel(x):
    avg = pool(x, 14)
    return np.stack([avg, np.sqrt(avg), np.sqrt(1.00001 - avg)], 1)


def channels(gray):
    x = gray.astype(np.float32) / 255
    return [hog(x, 12), hog(x, 8, 2), contrast(x, 9), pixel(x)]


def transform(gray):
    return [unit(f.reshape(len(gray), -1)) for f in channels(gray)]


def reflect(x, i):
    bins = [6, 5, 4, 3, 2, 1, 0, 11, 10, 9, 8, 7, 12, 17, 16, 15, 14, 13, 18]
    curv = [0, 1, 2, 3, 6, 7, 4, 5, 8, 9, 10, 11, 14, 15, 12, 13]
    order = [bins, bins, curv, [0, 1, 2]][i]
    n = [12, 8, 9, 14][i]
    return x.reshape(len(x), -1, n, n)[:, order, :, ::-1].reshape(x.shape).copy()
