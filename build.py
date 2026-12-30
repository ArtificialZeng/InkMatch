"""Build the local CPU backend. No network access or model download."""

import os, subprocess, shlex, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if __name__ == "__main__":
    opts = ["-dynamiclib"] if sys.platform == "darwin" else ["-shared"]
    subprocess.run(
        shlex.split(os.getenv("CXX", "c++"))
        + [
            "-std=c++17",
            "-O3",
            "-fPIC",
            "-pthread",
            "-ffast-math",
            *opts,
            "match.cpp",
            "-o",
            "_inkmatch.so",
        ],
        cwd=ROOT,
        check=True,
    )
