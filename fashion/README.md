# Fashion-MNIST • fixed features and one Cholesky solve

[Training-only selection record](plan.md) · [10,000 decisions](../evidence/fashion/test.csv) · [Paired comparisons](../evidence/fashion/paired.json) · [Scores](../evidence/fashion/scores.npy) · [Coefficients](../evidence/fashion/alpha.npy)

We tried a second task where [Jiayi Weng's original study](https://trinkle23897.github.io/beating-neural-nets/) reported a lower score for Fisher vectors than for a CNN. This uses the same no-neural-network and no-gradient-descent constraint, with a different task-specific algorithm. It does not transfer the fitted handwriting parameters to clothing.

| Official test, same order | Correct | Top-1 | Errors |
|---|---:|---:|---:|
| Reflection-invariant kernel ridge, this project | 9,501 | **95.01%** | 499 |
| Weng CNN, archived | 9,477 | 94.77% | 523 |
| Weng Fisher, archived | 9,361 | 93.61% | 639 |

The kernel and CNN were both correct on 9,286 images and both wrong on 308. The kernel alone got 215 right and the CNN alone got 191 right. The net gain is **24 images**. An approximate 95% interval for the difference, using paired per-image correctness differences stratified by true class, is **−0.15 to +0.63 percentage points**. The two-sided exact McNemar p-value is 0.254. This result is compatible with a tie. Against the archived Fisher classifier the difference is +1.40 points with an approximate interval of +0.99 to +1.81 points. These are comparisons to particular archived models, with no estimate of retraining variance.

The kernel gains 23 correct dress decisions, 13 sneaker decisions and 11 ankle-boot decisions versus the CNN. It loses 12 coat decisions. See all ten classes in the [summary](../evidence/fashion/summary.json). We verified that all 60,000 train and 10,000 test pixel arrays were unique within their own splits, with no train/test equality even after horizontal reflection. This does not exclude related products or near-duplicates. The comparison script checks the original labels and IDs against the pinned archive and recounts Weng's baselines without executing neural models.

## Algorithm

1. Extract four fixed, unit-normalized blocks from 28 × 28 grayscale pixels. Fine and coarse orientation histograms use two finite-difference spacings. The other two blocks capture signed local curvature statistics and pooled brightness with square-root transforms. Dimensions are 2,736, 1,216, 1,296 and 588. The spatial derivatives describe image edges. There is no differentiation of a loss function.
2. For each block, let x and y be its two unit descriptors and R its permutation under horizontal reflection. Use the sum of the ordinary and reflected polynomial kernels. The weights are (0.30, 0.10, 0.35, 0.25) and degrees (4, 6, 6, 12). The reflected comparison is symmetric because R is an orthogonal involution. Summing over this group preserves positive semidefiniteness by projecting the corresponding tensor features onto their invariant subspace.
3. Compute the lower triangle in blocks. Add 0.10 to the diagonal. Solve the positive-definite problem for all ten classes in a single Cholesky factorization. Targets are one-hot vectors minus 0.1 per class. Predict by multiplying the query-to-training kernel matrix by the saved coefficients. There is no iterative gradient optimization.

The training features determine a kernel on 60,000 anchors. **Dual inference requires those training images** in addition to the 2.4 MB of learned coefficients. The image cache uses about 1.40 GB of float32 descriptors. Dense training allocates a 14.4 GB Gram matrix plus feature storage and scratch space. Allow substantial memory headroom, preferably 32 GB or more for this run. No speed or deployment advantage over a CNN is claimed.

## Run from the project root

```sh
# Replay 128 spread-out test queries with the bundled coefficients
python3 fashion/infer.py

# Independently reorder the arithmetic and replay all 10,000 predictions
python3 fashion/replay.py

# Optional train-split validation, full refit, then scoring
python3 fashion/validate.py
python3 fashion/study.py
python3 fashion/score_clothing.py
python3 fashion/paired.py
```

The Python requirements match the main project. Use a 64-bit numerical stack. The full fit used Accelerate with the ILP64 entry point on Apple silicon. The non-macOS path uses SciPy's LAPACK wrapper and has not had an end-to-end run here. The first access fetches the pinned data from the [official Fashion-MNIST repository](https://github.com/zalandoresearch/fashion-mnist) and [the comparator archive](https://github.com/Trinkle23897/beating-neural-nets/tree/bbf62bc062c414a93d293769867ca0a9adfae2ae/four-cv-tasks). The default output for new runs is `rerun/fashion`.

The [run log](../evidence/fashion/train.log) records cumulative elapsed seconds on a shared machine. The 128-query replay reproduced the stored scores exactly. [Full replay](../evidence/fashion/replay.json) separately multiplies each feature block by the saved coefficients, reflects the anchors instead of the query and changes tile sizes. It also samples 256 of the 60,000 training rows to check the regularized equations. Both paths share the extractor and fitted coefficients. Neither is third-party certification.

Training-only validation guided six corrected configurations with reflection. The recipe was fixed in commit `b22638e` before the full run. The prediction and coefficient arrays were committed in `06fc3aa` before loading test labels for scoring. Commit order records this workflow without providing an independent timestamp.
