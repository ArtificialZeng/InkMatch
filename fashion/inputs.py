"""Fetch only public archives, pin every input and keep it out of the result bundle."""

import hashlib, json, os, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = Path(os.getenv("INK_DATA", ROOT.parent / ".data"))
PINS = json.loads((ROOT / "sources.json").read_text())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def get(name):
    path = DATA / name
    pin = PINS[name]
    if not path.exists():
        DATA.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", pin["url"], "-o", str(tmp)], check=True
        )
        if sha(tmp) != pin["sha256"]:
            raise ValueError("wrong download " + name)
        tmp.replace(path)
    if sha(path) != pin["sha256"]:
        raise ValueError("unrecognized " + name)
    return path
