"""Original toy line drawings for the offline CLI smoke test."""

from pathlib import Path
import cv2
import numpy as np


def draw(name, strokes):
    im = np.full((105, 105), 255, np.uint8)
    for stroke in strokes:
        cv2.polylines(im, [np.int32(stroke)], False, 0, 3)
    cv2.imwrite(str(Path(__file__).with_name(name + ".png")), im)


draw("bow", [[(15, 15), (87, 15), (17, 90), (87, 90), (15, 15)]])
draw("gate", [[(15, 86), (15, 20), (89, 20), (89, 86)], [(18, 50), (86, 50)]])
draw(
    "diamond",
    [[(46, 10), (90, 55), (51, 90), (13, 55), (46, 10)], [(16, 55), (90, 55)]],
)
draw(
    "query",
    [
        [(13, 81), (17, 26), (40, 22), (87, 21), (91, 89)],
        [(16, 48), (48, 50), (92, 48)],
    ],
)
