"""Independent implementation check. No C++ calls or learned parameters."""

from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
from pathlib import Path
import time, json
import numpy as np
from scipy.optimize import linear_sum_assignment
from files import get
from trials import decode
from ink_lite import describe, classify


def run(i):
    with ZipFile(get("episodes.zip")) as z:

        def folder(group):
            return sorted(
                k
                for k in z.namelist()
                if k.startswith(f"run{i:02d}/{group}/") and k.endswith(".png")
            )

        refs = folder("training")
        gallery = [describe(decode(z, k)) for k in refs]
        rows = [classify(decode(z, k), gallery)[1] for k in folder("test")]
        labels = dict(
            line.split()
            for line in z.read(f"run{i:02d}/class_labels.txt").decode().splitlines()
            if line.strip()
        )
        y = [refs.index(labels[q]) for q in folder("test")]
        return rows, y


if __name__ == "__main__":
    start = time.perf_counter()
    get("episodes.zip")
    with ProcessPoolExecutor(6) as pool:
        d, y = map(np.array, zip(*pool.map(run, range(1, 21))))
    assign = np.stack([linear_sum_assignment(c)[1] for c in d])
    print("seconds", round(time.perf_counter() - start, 3))
    summary = dict(
        hit=int((d.argmin(2) == y).sum()), assignment=int((assign == y).sum())
    )
    path = Path(__file__).parent / "evidence" / "official.npz"
    if path.is_file():
        ref = np.load(path)["polynomial"]
        summary.update(
            max_abs=float(abs(d - ref).max()),
            top1_disagreements=int((d.argmin(2) != ref.argmin(2)).sum()),
        )
    print(json.dumps(summary, indent=2))
    if (
        summary["hit"] != 385
        or summary["assignment"] != 400
        or summary.get("top1_disagreements", 0)
    ):
        raise RuntimeError("Numerical mismatch, check input and environment.")
