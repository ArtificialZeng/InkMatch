"""Write all prediction scores before scoring with the answer key."""

import argparse, hashlib, time
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from trials import decode, episodes, compare
from files import get
from inkmatch import score, weights


def official():
    with ZipFile(get("episodes.zip")) as z:
        groups = []
        for i in range(1, 21):
            keys = []
            for role in ("training", "test"):
                part = sorted(
                    k
                    for k in z.namelist()
                    if k.startswith(f"run{i:02d}/{role}/") and k.endswith(".png")
                )
                assert len(part) == 20
                keys.extend(part)
            groups.append((keys, np.stack([decode(z, k) for k in keys])))
    return np.stack([g[0] for g in groups]), [g[1] for g in groups]


def pixels(name):
    with ZipFile(get(name)) as z:
        return {
            k: hashlib.sha256(decode(z, k).tobytes()).digest()
            for k in z.namelist()
            if k.endswith(".png") and not k.startswith("__")
        }


def exclusion():
    fixed = set(pixels("episodes.zip").values())
    bank = pixels("omni_eval.zip")
    bg = set(pixels("omni_background.zip").values())
    remove = {k for k, v in bank.items() if v in fixed}
    assert len(fixed) == len(remove) == 800
    assert len(bank) == len(set(bank.values())) == 13180
    assert not bg.intersection(bank.values())
    return remove


def expanded():
    ds = list(episodes(get("omni_eval.zip"), 8, 20261230, exclusion()))
    names = np.stack([item[2] for item in ds])
    assert names.shape == (160, 40) and len(np.unique(names)) == 6400
    return names, [item[3] for item in ds]


def main(out, split):
    start = time.perf_counter()
    keys, images = official() if split == "official" else expanded()
    raw, ctx = compare(images)
    d = score(raw, ctx, weights())
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / (split + ".npz"),
        keys=keys,
        cost=d,
        position=raw[..., 11],
        direction=raw[..., 14],
        smooth=raw[..., 41],
        polynomial=raw[..., 56],
    )
    print(split, d.shape, "prediction seconds", round(time.perf_counter() - start, 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("rerun"))
    parser.add_argument("split", choices=["official", "expanded"])
    a = parser.parse_args()
    main(a.out, a.split)
