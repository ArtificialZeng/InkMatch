"""Offline query runner. Example requests are in example/. Only use trusted paths."""

import json, sys
from pathlib import Path
import cv2
import numpy as np


def recognize(request, base):
    def load(name):
        path = base / Path(name)
        if not path.is_file():
            raise ValueError("image not found: " + str(path))
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None or not 2 <= min(image.shape) <= max(image.shape) <= 512:
            raise ValueError("expected a decodable image up to 512 x 512: " + str(path))
        return image

    mapping = request["gallery"]
    if not isinstance(mapping, dict) or not 2 <= len(mapping) <= 128:
        raise ValueError("supply 2 to 128 distinct label-to-image mappings")
    if ("queries" in request) == ("query" in request):
        raise ValueError("supply either query or queries")
    queries = request["queries"] if "queries" in request else [request["query"]]
    if not isinstance(queries, list) or not queries:
        raise ValueError("queries must be a nonempty array")
    labels = list(mapping)
    images = [load(path) for path in mapping.values()]
    model = request.get("model", "full")
    if model == "pocket":
        from pocket import Pocket

        classify = Pocket(images, labels).predict
    elif model == "lite":
        from ink_lite import describe, classify as predict_lite

        gallery = [describe(im) for im in images]

        def classify(im):
            first, costs = predict_lite(im, gallery)
            second = np.argsort(costs, kind="stable")[1]
            return dict(
                label=labels[first],
                runner_up=labels[second],
                gap=float(costs[second] - costs[first]),
            )

    elif model == "full":
        from inkmatch import Gallery

        gallery = Gallery(images, labels)

        def classify(im):
            rank = gallery.rank(im)
            return dict(
                label=rank[0]["label"], gap=rank[1]["gap_to_best"], ranking=rank
            )

    else:
        raise ValueError("unknown model, choose pocket, lite or full")
    results = [classify(load(name)) for name in queries]
    return results[0] if "query" in request else {"model": model, "results": results}


if __name__ == "__main__":
    try:
        if len(sys.argv) > 1:
            p = Path(sys.argv[1])
            data = recognize(json.loads(p.read_text()), p.parent)
        else:
            data = recognize(json.load(sys.stdin), Path.cwd())
        print(json.dumps(data, ensure_ascii=False, allow_nan=False))
    except (KeyError, ValueError, OSError, TypeError, RuntimeError, cv2.error) as e:
        print(json.dumps(dict(error=str(e)), ensure_ascii=False))
        sys.exit(1)
