"""Exploratory matched audit. Keep all original references and candidate classes.
Enumerate every non-reference drawing for each original query class.
"""

import csv
from zipfile import ZipFile
from pathlib import Path
import argparse
import json
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from files import ROOT, get
from predict import pixels
from trials import decode, _encode_images
from inkmatch import distances, score, weights, context


def main(out):
    bank = pixels("omni_eval.zip")
    src = {v: k for k, v in bank.items()}
    fixed = {k: src[v] for k, v in pixels("episodes.zip").items()}
    assert len(fixed) == 800 and all(int(s[-6:-4]) <= 8 for s in fixed.values())
    with (ROOT / "evidence" / "official.csv").open() as f:
        rows = list(csv.DictReader(f))
    galleries = []
    queries = []
    meta = []
    reports = []
    with ZipFile(get("omni_eval.zip")) as z:
        for i in range(20):
            refs = [
                fixed[f"run{i+1:02d}/training/class{c+1:02d}.png"] for c in range(20)
            ]
            ref_i = {int(k[-6:-4]) for k in refs}
            assert len(ref_i) == 1
            ref_i = ref_i.pop()
            galleries.append([decode(z, k) for k in refs])
            group = rows[20 * i : 20 * i + 20]
            qnames = [fixed[r["query"]] for r in group]
            qset = {int(k[-6:-4]) for k in qnames}
            assert len(qset) == 1 and ref_i not in qset
            official = qset.pop()
            images = []
            info = []
            for idx in range(1, 21):
                if idx == ref_i:
                    continue
                for r, k in zip(group, qnames):
                    key = k[:-6] + f"{idx:02d}.png"
                    assert key in bank and key[:-6] == refs[int(r["true_index0"])][:-6]
                    images.append(decode(z, key))
                    info.append(
                        (
                            r["alphabet"],
                            i + 1,
                            ref_i,
                            idx,
                            int(idx == official),
                            key,
                            int(r["true_index0"]),
                            int(r["ink"]),
                        )
                    )
            queries.append(images)
            meta.append(info)
    with ProcessPoolExecutor(8) as p:
        g = np.stack(list(p.map(_encode_images, galleries)))
        q = np.stack(list(p.map(_encode_images, queries)))
    ctx = context(distances(g, g, 8))
    raw = distances(q, g, 8)
    d = score(raw, ctx, weights())
    pred = d.argmin(2)
    lite = raw[..., 56].argmin(2)
    out.mkdir(exist_ok=True, parents=True)
    with (out / "redraw.csv").open("w", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "alphabet",
                "episode",
                "template_slot",
                "query_slot",
                "original",
                "source",
                "true_index0",
                "ink",
                "lite",
            ]
        )
        for i, block in enumerate(meta):
            for j, r in enumerate(block):
                if r[4]:
                    assert pred[i, j] == r[-1]
                w.writerow([*r[:-1], pred[i, j], lite[i, j]])
    summarize(out)


def summarize(out):
    with (out / "redraw.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(records) == 7600
    groups = {
        "original": [],
        "other_01_08": [],
        "09_20": [],
        "all": [],
        "replacement_only": [],
    }
    byslot = {k: [] for k in range(1, 21)}
    for r in records:
        s = int(r["query_slot"])
        groups["all"].append(r)
        if int(r["original"]):
            groups["original"].append(r)
        else:
            groups["replacement_only"].append(r)
            groups["other_01_08" if s <= 8 else "09_20"].append(r)
        byslot[s].append(r)

    def table(g):
        return {
            k: dict(
                n=len(v),
                ink=sum(r["ink"] == r["true_index0"] for r in v),
                lite=sum(r["lite"] == r["true_index0"] for r in v),
            )
            for k, v in g.items()
        }

    a = table(groups)
    result = dict(
        groups=a,
        slots=table(byslot),
        unique_source_images=len({r["source"] for r in records}),
    )
    (out / "redraw.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("rerun"))
    main(p.parse_args().out)
