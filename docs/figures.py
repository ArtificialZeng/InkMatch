"""Generate the decision map from the released CSVs, with no task images."""

from pathlib import Path
from collections import Counter
import csv, html

root = Path(__file__).resolve().parents[1]


def rows(name):
    with (root / "evidence" / name).open() as fp:
        return list(csv.DictReader(fp))


def create():
    cnn = rows("official.csv")
    tiny = rows("pocket/official.csv")
    colors = {
        (1, 1): "#aec7ca",
        (1, 0): "#006b59",
        (0, 1): "#d17629",
        (0, 0): "#533e65",
    }
    labels = ["Both correct", "Only Pocket correct", "Only CNN correct", "Both wrong"]
    data = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 542" width="1080" height="542" role="img" aria-labelledby="title desc">',
        '<title id="title">InkMatch Pocket and Weng CNN decisions</title>',
        '<desc id="desc">400 original Omniglot queries by episode. Pocket and the archived CNN get 389 and 373 correct respectively. Each square is one decision.</desc>',
        '<rect width="1080" height="542" fill="#f7f8f4" rx="12"/>',
    ]

    def label(x, y, t, s=18, weight=400, color="#14333c", anchor="start"):
        data.append(
            f'<text x="{x}" y="{y}" font-family="Arial,Helvetica,sans-serif" font-size="{s}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{html.escape(t)}</text>'
        )

    label(40, 47, "INKMATCH    /    OMNIGLOT", 16, 700, "#006b59")
    label(40, 101, "Which drawing matches?", 36, 700)
    label(40, 139, "400 single-query trials, 20 candidates each", 21)
    label(40, 219, "97.25%", 52, 700, "#006b59")
    label(302, 219, "93.25%", 52, 700)
    label(41, 250, "Pocket   ·   389 / 400", 20)
    label(303, 250, "Weng CNN   ·   373 / 400", 20)
    count = Counter()
    for i, (a, b) in enumerate(zip(cnn, tiny, strict=True)):
        assert a["query"] == b["query"] and a["true_index0"] == b["true_index0"]
        state = (
            int(b["pocket"] == b["true_index0"]),
            int(a["cnn"] == a["true_index0"]),
        )
        count[state] += 1
        x = 622 + 20 * (i % 20)
        y = 53 + 20 * (i // 20)
        data.append(
            f'<rect x="{x}" y="{y}" width="17" height="17" rx="3" fill="{colors[state]}"/>'
        )
    for j, (k, c) in enumerate(colors.items()):
        y = 318 + j * 41
        data.append(
            f'<rect x="41" y="{y-15}" width="17" height="17" rx="3" fill="{c}"/>'
        )
        label(76, y, labels[j], 21)
        label(486, y, str(count[k]), 22, 700, anchor="end")
    for i in [1, 5, 10, 15, 20]:
        label(630 + 20 * (i - 1), 38, str(i), 14, 400, "#375960", "middle")
        label(609, 67 + 20 * (i - 1), str(i), 14, 400, "#375960", "end")
    label(
        821,
        483,
        "Rows are episodes. Columns are queries.",
        18,
        400,
        "#375960",
        "middle",
    )
    label(
        40,
        513,
        "Repeated benchmark. On 1,880 new queries Pocket scores 88.30%. No CNN scores for that split.",
        18,
        400,
        "#375960",
    )
    data.append("</svg>")
    return "\n".join(data) + "\n"


if __name__ == "__main__":
    (root / "docs/decisions.svg").write_text(create())
