# InkMatch

**Can a program recognize a new character after seeing one example?** InkMatch compares the geometry of two drawings, estimates how their strokes could bend to line up, and ranks candidates by the remaining differences. No neural network, pretrained features or gradient descent enters fitting or prediction. AI assisted with coding.

[中文研究速览](README.zh-CN.md) · [Reusing the code](AI_USAGE.md) · [Eight-byte comparison rule](docs/POCKET.md) · [Clothing experiment](fashion/README.md) · [MIT](LICENSE)

![All 400 decisions compared with Weng's archived CNN, with the score on the new split shown underneath](docs/decisions.svg)

## What held up on new drawings?

| Single-query setting | Pocket | Full | Lite | Weng CNN | Weng Fisher |
|---|---:|---:|---:|---:|---:|
| [Original 400](evidence/pocket/official.csv) | **97.25%** | 97.00% | 96.25% | 93.25% | 90.00% |
| [Resampled 3,200](evidence/pocket/expanded.csv) | 89.50% | **89.94%** | 87.75% | — | — |
| [Fresh 1,880](evidence/pocket/fresh.csv) | 88.30% | **88.99%** | 85.64% | — | — |

The 80-line [Lite implementation](ink_lite.py) needs no fitted file. The full method learns 136 float32 coefficients. **Pocket compresses those 544 bytes to eight** by retaining 16 signed four-bit coefficients. Code, math libraries, gallery images and the review rule are extra. Eight bytes do not encode the entire recognizer.

The full matcher was fixed before the first 400-query evaluation. Pocket was developed later and revisits the first two sets. New evidence comes from 3,760 previously unused drawings in 17 alphabets. On that split Pocket loses 13 correct decisions to the full scorer. Flagging small score gaps sends 341 queries for review. Pocket gets **1,473 of the remaining 1,539 correct** (95.71% at 81.86% coverage). Review does not fix mistakes automatically.

The baselines above are recounted from [Jiayi Weng's archived predictions](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/four-cv-tasks) on the [original Omniglot episodes](https://github.com/brendenlake/omniglot). No global assignment constraint is used in this table. A dash means no archived comparator for that split.

**Second task.** On [Fashion-MNIST](fashion/README.md), a separate reflection-invariant kernel classifier scored 9,501/10,000 (95.01%). Weng's archived CNN got 9,477 and Fisher got 9,361. The paired difference of 24 images versus the CNN is inconclusive (two-sided exact McNemar p = 0.254). The clothing system has a much larger memory footprint. Neither experiment establishes a world record or general superiority over neural networks.

## Try it without compiling

```sh
python3 -m pip install -r requirements.txt
python3 recognize.py example/pocket.json
```

To process your own symbols, replace the gallery paths and the query paths in the [sample request](example/pocket.json). For a guided walk through the 400 original questions, run `python3 board.py` and open the generated `explorer.html` locally. It reads the archived decisions and fetches only the pinned task images.

## Run the glyph study

The recorded environment used Python 3.13.5 on Apple silicon, Apple clang 21 and an 8-worker batch configuration. Build on macOS or Linux with a C++17 compiler. The Lite implementation does not require compilation. From this folder run the following.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 verify.py
python3 audit_followups.py
python3 audit_release.py
python3 build.py
python3 -m unittest discover -s tests -v
python3 recognize.py example/request.json
python3 recognize.py example/pocket.json
```

The full example should return **gate**. The Pocket batch should give **gate** then **diamond**. The offline audit checks the frozen input digests, recomputes the assignment and single predictions from both sets of internal scores, and counts all archived decisions. It does not download the original archive. For a fresh reproduction, leave assertions enabled and run the following.

```sh
python3 check_lite.py
python3 predict.py official
python3 score.py official
python3 verify.py --permutation
python3 predict.py expanded
python3 score.py expanded
python3 redraw.py
python3 control.py
python3 fit.py
python3 fit_pocket.py
python3 pocket_eval.py official
python3 pocket_eval.py fresh
python3 pocket_eval.py expanded
```

The first data access needs curl and a network connection unless the files listed in [sources.json](sources.json) already exist in `.data` or the directory named by `INK_DATA`. Every input is SHA-256 checked. Fresh predictions and summaries default to `rerun/`, fitting to `refit/`. The recognizer reads the bundled `metric.f32`. Test a refit by copying that file from `refit/` into a **separate** checkout and rerunning predict and score there. The selection checksum is specific to the bundled version. Compare per-query decisions before comparing floats across CPUs. The C++ build enables fast math.

To inspect just the no-weight variant, take [ink_lite.py](ink_lite.py) and see [AI_USAGE.md](AI_USAGE.md). To reconstruct the interactive page from the archived CSV and original PNGs, run `python3 board.py`. The board displays stored decisions. It cannot process a new image. The Python interface can.

## From ink to one decision in the original full matcher

1. Threshold each grayscale image at 128. Thin foreground strokes, normalize their position and extent, then choose 88 skeleton sites by farthest-point sampling. Repeat points cyclically if necessary.
2. Around each site, accumulate soft direction histograms with 12 sectors at three radii. Use the square roots of normalized counts. Compare points using squared position differences and the three squared histogram distances with relative weights 1, 0.35 and 0.10.
3. Match the two drawings in both directions. Soft correspondences vote for displacements. Fit a cubic displacement field with ten basis functions per coordinate by regularized least squares, then recompute correspondences. Six rounds of two direct linear solves lead to a seventh cost evaluation. Average the row and column minima. This is the standalone Lite distance and frozen raw channel 56.
4. The main scorer adds global shape statistics, direction and crossing measures, smoothed displacements, and other residual summaries for 68 raw comparisons per pair. Compress positive distances logarithmically. For each reference, concatenate its mean transformed comparison with all *other references*. The resulting 136-dimensional comparison sees one query and the gallery only. The gallery comparison is cached.
5. On background data solve a regularized Fisher discriminant using all incorrect pairs. For each query keep its three closest incorrect candidates under that first solution. Solve again using those hard negatives. In both solves use the sum of within-group covariances with diagonal loading 0.1 and the mean difference as the right hand side. Ship the second solution as 136 little-endian float32 numbers, 544 bytes. Code, libraries, instance-specific alignments and reference images are additional. Lowest cost wins.

## Original study design and provenance

- Fitting used 9,360 distinct file paths from 26 background alphabets with at least 20 classes. Each alphabet supplied nine 20-way episodes. The five alphabet-grouped development folds informed engineering choices. Their scores are development estimates. Tree embeddings, smoother variants and tree classifiers were explored before selection. No search over the final 400 scores chose the main method.
- The local plan and file hashes were written before the official predictions. [selection.sha256](evidence/selection.sha256) is an integrity record, with a local machine timestamp. It provides no third-party timestamp or formal preregistration. The primary comparator and analysis were chosen with aggregate baseline accuracies already known.
- The score script checks all support and query IDs, looks up the original class labels in the episode ZIP and independently matches the decoded pixel digests to source characters. It checks the archived labels, alphabet grouping, and both comparator counts before reporting. Weng's files are pinned at [bbf62bc](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/four-cv-tasks). The pin covers the archived scores, not an independently trained model.
- The [original tasks](https://github.com/brendenlake/omniglot) share alphabets and classes. Grouping the paired differences by the ten alphabets gives a 50,000-draw percentile bootstrap and an exhaustive two-sided sign-flip comparison under independent sign symmetry. This is limited evidence from ten groups. The unclustered exact McNemar value is descriptive only. The secondary analyses are exploratory.
- Main and diagnostic channels were frozen in C++ before evaluation. The 80-line Python version was written after observing channel 56. A first port changed arithmetic grouping and memory layout, altering four decisions. Matching the specified normalization and array layout restored agreement on all 400. The draft score is excluded. Software translation by the same research effort is not independent replication.
- Two repeatability checks on the same machine include reordering the gallery and queries and a fresh Python dependency environment. The latter yielded matching official prediction arrays and identical score CSV and JSON. No cross-platform or hardware latency claim is made.
- The rows in the fixed-gallery sweep and paired-gallery follow-up reuse source material. Do not pool their denominators with the image-disjoint extension. The new episodes have no Weng CNN predictions.

## Relevant prior work

The use of spatial distributions and deformable matching has a long history, including [Belongie, Malik and Puzicha, 2002](https://doi.org/10.1109/34.993558). The evaluation follows [Lake et al.'s within-alphabet challenge](https://www.cs.princeton.edu/~bl8144/papers/LakeEtAlOmniglotProgress.pdf). Compare also [Learning from one and only one shot](https://www.nature.com/articles/s44387-025-00017-7) and [Polis and Ilin on relational matching](https://acris.aalto.fi/ws/portalfiles/portal/87261494/A_Relational_Model_for_One_Shot_Classification_of_Images_and_Pen_Strokes.pdf). This project investigates a specific alternative to [Weng's published experiment](https://trinkle23897.github.io/beating-neural-nets/). It does not establish historical priority or superiority over neural approaches generally.

Original program code is available under the [MIT license](LICENSE), copyright 2026 ArtificialZeng. See [credits and third-party terms](NOTICE.md).

## More files

- [Short Chinese article](NEWS.zh.md) and [quiz generator](board.py)
- [Post-hoc query redraws](evidence/redraw.json) and [fixed-query reference swap](evidence/control.json)
- [Environment comparison](evidence/repeatability.json), [order permutation](evidence/permutation.txt) and [geometric implementation check](evidence/lite_check.txt)

Inside the extracted folder, `shasum -a 256 -c SHA256SUMS` verifies the complete deliverable against the included integrity manifest. Source images in the interactive page are from Omniglot, not part of the predictor. The CSV files use zero-based class indices. In secondary.json, only_ink means the first named method in that comparison, and only_other means the second method.
