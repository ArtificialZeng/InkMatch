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
    rows = []
    with (ROOT / "evidence" / "official.csv").open() as f:
        for r in csv.DictReader(f):
            rows.append(
                [
                    r["alphabet"],
                    *[
                        int(r[k])
                        for k in ["true_index0", "ink", "polynomial", "cnn", "fisher"]
                    ],
                ]
            )
    data = json.dumps([rows, images], separators=(",", ":"))
    template = (ROOT / "explorer.in").read_text()
    (ROOT / "explorer.html").write_text(template.replace("__RECORDS__", data))


if __name__ == "__main__":
    build()
