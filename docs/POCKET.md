# Pocket • a 64-bit fitted metric

[Selection plan](../pocket-plan.md) · [Background resampling](../evidence/pocket_dev.json) · [Fresh decisions](../evidence/pocket/fresh.csv) · [Portable code](../pocket.py)

## What changed

The first study produces 68 numbers for each query–reference pair and 68 more for that reference's mean comparison to the other references. The original linear scorer stores 136 float32 coefficients. We compressed that part of the recognizer by **68×**. The new file is eight bytes, containing 16 signed four-bit integers. It requires the geometric matching program plus per-task examples. The 80-line Lite matcher uses no fitted coefficient file at all.

Pocket uses the following eight numbers in this order. Larger values indicate more dissimilar drawings.

| Comparison | Transformation | Query weight | Gallery weight |
|---|---|---:|---:|
| Mean residual after polynomial alignment | log(0.001 + residual) | 7 | −3 |
| Larger directed residual after displacement smoothing | log(0.001 + residual) | 3 | 0 |
| Normalized skeleton length difference | log(1 + 2d) | 0 | −1 |
| Log aspect ratio difference | log(1 + 2d) | 1 | −1 |
| Endpoint count difference | log(1 + 0.5d) | 1 | −1 |
| Connected component count difference | log(1 + d) | 4 | −3 |
| Enclosed hole count difference | log(1 + d) | 2 | −2 |
| Normalized hole area difference | log(1 + 50d) | 1 | 0 |

Here d is an absolute difference. Let F(q,r) be the eight transformed comparisons. Add the dot product of the first eight weights with F(q,r) to the dot product of the last eight with the average of F(r,s) over other gallery items s. Each prediction uses its own query only. Choose the minimum score. The gallery term can correct for the fact that some templates are unlike every other template, independent of the query.

A two-stage discriminant uses 26 background alphabets. It keeps seven hard negatives per query on the second solve. Rescale all 16 coefficients by seven divided by the largest absolute coefficient, round to the nearest integer, then pack high nibble first in two's complement. The exact bytes are `73 01 14 21 d0 ff fd e0`. This file is only the final comparison rule. Morphology, descriptor parameters, alignment, normalization, the review threshold and reference images all remain necessary. We did not measure an end-to-end memory or speed advantage over CNNs.

## Results with no cross-query assignment

| Scope | Original 544 B | Pocket 8 B | Lite | CNN archive |
|---|---:|---:|---:|---:|
| Original 400, repeated | 388 | **389** | 385 | 373 |
| Expanded 3,200, repeated | **2,878** | 2,864 | 2,808 | unavailable |
| Fresh 1,880 | **1,673** | 1,660 | 1,610 | unavailable |

We knew the earlier aggregate scores before designing Pocket. The original and expanded sets are repeat measurements. In the original 400, Pocket wins 22 and loses 6 disagreements in correctness against Weng's CNN. Changing from the full scorer to Pocket fixes two cases and breaks one. The small gain on this benchmark does not generalize to the other two sets. Keep the full method available when accuracy matters more than coefficient size.

The [holdout script](../pocket_eval.py) excluded 8,640 unique source paths observed in the earlier trials and follow-ups. Source images are unique by decoded hash within the evaluation bank. The remaining 4,540 images yielded 94 disjoint 20-way episodes using 3,760 images from 17 alphabets. The greedy schedule favors classes with more drawings left. It stops in an alphabet when fewer than 20 classes have two drawings remaining. It does not hold out every class name. Each test compares only within one alphabet. The 1,880 queries span repeated classes and alphabets and are not independent Bernoulli trials.

## Review policy

Flag for review when the best cost and second-best cost differ by less than two. On background out-of-fold decisions the rule retained 4,035 of 4,680, with 3,854 correct. The threshold was fixed before Pocket evaluation. A flag leaves the nearest guess available for inspection. No human correction has been included.

| Set | Kept | Correct among kept | Flagged | Errors still kept |
|---|---:|---:|---:|---:|
| Original | 372 / 400 | 372 / 372 (100%) | 28 | 0 |
| Expanded | 2,750 / 3,200 | 2,614 / 2,750 (95.05%) | 450 | 136 |
| Fresh | 1,539 / 1,880 | 1,473 / 1,539 (95.71%) | 341 | 66 |

The zero-error subset on the repeated benchmark is not an error guarantee. In fresh trials the review rule flags 154 of the 220 mistakes. It also flags 187 correct guesses. Recalibrate the rule on a separate labeled development set when the gallery size or drawing distribution changes. The method cannot detect arbitrary out-of-gallery symbols reliably.

## Checks and scope

The portable implementation in [pocket.py](../pocket.py) reuses [ink_lite.py](../ink_lite.py) and implements the smoothing path with array operations. Its predictions and review decisions agree on all 400 original queries with the selected channels of the compiled v1 backend. The larger studies use the compiled backend. No third-party replication is implied. Full scores and both decision vectors for the original task are in [official.npz](../evidence/pocket/official.npz).

The original score distributions were already public. The local plan and digests pin this iteration and are not an external preregistration. The background subset and quantization search was exploratory. The holdout outcome ends this round of tuning.
