"""Read one JSON request from stdin or a file. All image paths are local."""

import json, sys
from pathlib import Path
import cv2
from inkmatch import Gallery


def recognize(request, base):
    def load(name):
        p = base / Path(name)
        if not p.is_file():
            raise ValueError("image not found: " + str(p))
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise ValueError("cannot decode " + str(p))
        return im

    mapping = request["gallery"]
    if not isinstance(mapping, dict) or not 2 <= len(mapping) <= 128:
        raise ValueError("supply 2 to 128 label-to-image mappings")
    gal = Gallery([load(s) for s in mapping.values()], list(mapping))
    rank = gal.rank(load(request["query"]))
    return dict(label=rank[0]["label"], gap=rank[1]["gap_to_best"], ranking=rank)


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            p = Path(sys.argv[1])
            data = recognize(json.loads(p.read_text()), p.parent)
        else:
            data = recognize(json.load(sys.stdin), Path.cwd())
    except (KeyError, ValueError, OSError, TypeError, RuntimeError) as e:
        print(json.dumps(dict(error=str(e)), ensure_ascii=False))
        sys.exit(1)
    print(json.dumps(data, ensure_ascii=False, allow_nan=False))
