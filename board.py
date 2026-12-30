"""Assemble an offline, read-only explorer from the official PNGs and our rows."""

import base64, csv, json
from zipfile import ZipFile
from pathlib import Path
from files import ROOT, get


def build():
    with ZipFile(get("episodes.zip")) as z:
        images = {
            k: base64.b64encode(z.read(k)).decode()
            for k in z.namelist()
            if k.endswith(".png")
        }
    with (ROOT / "evidence" / "pocket" / "official.csv").open() as f:
        extra = {r["query"]: r for r in csv.DictReader(f)}
    rows = []
    with (ROOT / "evidence" / "official.csv").open() as f:
        for r in csv.DictReader(f):
            compact = extra[r["query"]]
            assert compact["true_index0"] == r["true_index0"]
            rows.append(
                [
                    r["alphabet"], int(r["true_index0"]), int(compact["review"]), int(compact["pocket"]),
                    *[
                        int(r[k])
                        for k in ["ink", "polynomial", "cnn", "fisher"]
                    ],
                ]
            )
    data = json.dumps([rows, images], separators=(",", ":"))
    template = (ROOT / "explorer.in").read_text()
    (ROOT / "explorer.html").write_text(template.replace("__RECORDS__", data))


if __name__ == "__main__":
    build()
