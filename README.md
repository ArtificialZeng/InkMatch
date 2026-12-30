# InkMatch · One-shot recognition by deformable geometry

On the 400 original within-alphabet Omniglot trials, the locally frozen matcher gets **388/400** single-query decisions correct. Its geometric subroutine gets **385/400** and has a standalone 80-line Python implementation. The corresponding archived CNN and Fisher predictions from Jiayi Weng get **373/400** and **360/400**. The main method drops to **2,878/3,200** under a broader, image-disjoint resampling protocol. This package includes the failures.

[中文研究报告](REPORT.zh.md) · [Interactive original trials](explorer.html) · [Use from another AI](AI_USAGE.md) · [Original selection plan](plan.md) · [Per-query decisions](evidence/official.csv)

This is a local research artifact developed with a coding agent. It has no external certification or claim of a world record. The code that describes, fits and classifies glyphs uses no neural network, pretrained features, loss gradients, online service or pen trajectories. The article motivating this test and the archived comparators are external work. No CNN was trained or executed here.

## Run

The recorded environment used Python 3.13.5 on Apple silicon, Apple clang 21 and an 8-worker batch configuration. Build on macOS or Linux with a C++17 compiler. The Lite implementation does not require compilation. From this folder run the following.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 verify.py
python3 audit_followups.py
python3 build.py
python3 -m unittest discover -s tests -v
python3 recognize.py example/request.json
```

The bundled example should return **gate**. The offline audit checks the frozen input digests, recomputes the assignment and single predictions from both sets of internal scores, and counts all archived decisions. It does not download the original archive. For a fresh reproduction, leave assertions enabled and run the following.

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
```

The first data access needs curl and a network connection unless the files listed in [sources.json](sources.json) already exist in `.data` or the directory named by `INK_DATA`. Every input is SHA-256 checked. Fresh predictions and summaries default to `rerun/`, fitting to `refit/`. The recognizer reads the bundled `metric.f32`. Test a refit by copying that file from `refit/` into a **separate** checkout and rerunning predict and score there. The selection checksum is specific to the bundled version. Compare per-query decisions before comparing floats across CPUs. The C++ build enables fast math.

To inspect just the no-weight variant, take [ink_lite.py](ink_lite.py) and see [AI_USAGE.md](AI_USAGE.md). To reconstruct the interactive page from the archived CSV and original PNGs, run `python3 board.py`. The board displays stored decisions. It cannot process a new image. The Python interface can.

## From ink to one decision

1. Threshold each grayscale image at 128. Thin foreground strokes, normalize their position and extent, then choose 88 skeleton sites by farthest-point sampling. Repeat points cyclically if necessary.
2. Around each site, accumulate soft direction histograms with 12 sectors at three radii. Use the square roots of normalized counts. Compare points using squared position differences and the three squared histogram distances with relative weights 1, 0.35 and 0.10.
3. Match the two drawings in both directions. Soft correspondences vote for displacements. Fit a cubic displacement field with ten basis functions per coordinate by regularized least squares, then recompute correspondences. Six rounds of two direct linear solves lead to a seventh cost evaluation. Average the row and column minima. This is the standalone Lite distance and frozen raw channel 56.
4. The main scorer adds global shape statistics, direction and crossing measures, smoothed displacements, and other residual summaries for 68 raw comparisons per pair. Compress positive distances logarithmically. For each reference, concatenate its mean transformed comparison with all *other references*. The resulting 136-dimensional comparison sees one query and the gallery only. The gallery comparison is cached.
5. On background data solve a regularized Fisher discriminant using all incorrect pairs. For each query keep its three closest incorrect candidates under that first solution. Solve again using those hard negatives. In both solves use the sum of within-group covariances with diagonal loading 0.1 and the mean difference as the right hand side. Ship the second solution as 136 little-endian float32 numbers, 544 bytes. Code, libraries, instance-specific alignments and reference images are additional. Lowest cost wins.

## Study design and provenance

- Fitting used 9,360 distinct file paths from 26 background alphabets with at least 20 classes. Each alphabet supplied nine 20-way episodes. The five alphabet-grouped development folds informed engineering choices. Their scores are development estimates. Tree embeddings, smoother variants and tree classifiers were explored before selection. No search over the final 400 scores chose the main method.
- The local plan and file hashes were written before the official predictions. [selection.sha256](evidence/selection.sha256) is an integrity record, with a local machine timestamp. It provides no third-party timestamp or formal preregistration. The primary comparator and analysis were chosen with aggregate baseline accuracies already known.
- The score script checks all support and query IDs, looks up the original class labels in the episode ZIP and independently matches the decoded pixel digests to source characters. It checks the archived labels, alphabet grouping, and both comparator counts before reporting. Weng's files are pinned at [bbf62bc](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/four-cv-tasks). The pin covers the archived scores, not an independently trained model.
- The [original tasks](https://github.com/brendenlake/omniglot) share alphabets and classes. Grouping the paired differences by the ten alphabets gives a 50,000-draw percentile bootstrap and an exhaustive two-sided sign-flip comparison under independent sign symmetry. This is limited evidence from ten groups. The unclustered exact McNemar value is descriptive only. The secondary analyses are exploratory.
- Main and diagnostic channels were frozen in C++ before evaluation. The 80-line Python version was written after observing channel 56. A first port changed arithmetic grouping and memory layout, altering four decisions. Matching the specified normalization and array layout restored agreement on all 400. The draft score is excluded. Software translation by the same research effort is not independent replication.
- Two repeatability checks on the same machine include reordering the gallery and queries and a fresh Python dependency environment. The latter yielded matching official prediction arrays and identical score CSV and JSON. No cross-platform or hardware latency claim is made.
- The rows in the fixed-gallery sweep and paired-gallery follow-up reuse source material. Do not pool their denominators with the image-disjoint extension. The new episodes have no Weng CNN predictions.

## Relevant prior work

The use of spatial distributions and deformable matching has a long history, including [Belongie, Malik and Puzicha, 2002](https://doi.org/10.1109/34.993558). The evaluation follows [Lake et al.'s within-alphabet challenge](https://www.cs.princeton.edu/~bl8144/papers/LakeEtAlOmniglotProgress.pdf). Compare also [Learning from one and only one shot](https://www.nature.com/articles/s44387-025-00017-7) and [Polis and Ilin on relational matching](https://acris.aalto.fi/ws/portalfiles/portal/87261494/A_Relational_Model_for_One_Shot_Classification_of_Images_and_Pen_Strokes.pdf). This project investigates a specific alternative to [Weng's published experiment](https://trinkle23897.github.io/beating-neural-nets/). It does not establish historical priority or superiority over neural approaches generally.

Original task images in the offline explorer are credited to Brenden Lake, Ruslan Salakhutdinov and Joshua Tenenbaum. Data and comparator materials retain their authors' terms. No publication, external release or license grant has been made on the user's behalf.

## More files

- [Short Chinese article](NEWS.zh.md) and [offline quiz](explorer.html)
- [Post-hoc query redraws](evidence/redraw.json) and [fixed-query reference swap](evidence/control.json)
- [Environment comparison](evidence/repeatability.json), [order permutation](evidence/permutation.txt) and [geometric implementation check](evidence/lite_check.txt)

Inside the extracted folder, `shasum -a 256 -c SHA256SUMS` verifies the complete deliverable against the included integrity manifest. Source images in the interactive page are from Omniglot, not part of the predictor. The CSV files use zero-based class indices. In secondary.json, only_ink means the first named method in that comparison, and only_other means the second method.
