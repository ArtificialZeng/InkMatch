# Use InkMatch in another project

Use a gallery of individual black symbols on white paper, one example per label. Images should be centered and tightly cropped with a little white space. Preserve aspect ratio. The Omniglot evaluation used 105 × 105 pixel images with 20 candidate labels. Avoid full pages, photographs, color features and writer identification. Scores always favor one known candidate. Do not use these algorithms as open-set detectors.

## Pocket · default for a small standalone integration

Copy [pocket.py](pocket.py), [pocket.i4](pocket.i4) and [ink_lite.py](ink_lite.py) together and retain the [MIT license](LICENSE). Install the Python dependencies in [requirements.txt](requirements.txt). No compiler, benchmark files or network access are needed for inference once dependencies are installed.

```python
from pocket import Pocket

# Arrays are grayscale uint8. Each image must be one drawing.
matcher = Pocket(reference_images, labels)
result = matcher.predict(query_image)
if result["review"]:
    queue_for_review(query_image, result["label"], result["runner_up"])
else:
    record_prediction(result["label"])
```

The example uses two application-specific callbacks. A result contains label, runner_up, gap and review. Reuse the matcher when the gallery is fixed. A new query cannot affect the next one. Adding a new label changes reference context, so rebuild the object. Gaps are cost differences with no probability calibration. A gap below two flags uncertainty. The cutoff was derived on a development set with 20-way episodes and must be validated on the intended domain. The four examples in the demo folder provide a functional smoke test only.

## Local JSON interface

```sh
python3 recognize.py example/pocket.json
```

Pass a JSON file or pipe JSON to stdin. Relative paths resolve beside the request file or from the working directory when using stdin. Use only trusted image paths. This command is a local tool and should never be exposed directly to arbitrary users.

```json
{
  "model": "pocket",
  "gallery": {"triangle": "a.png", "diamond": "b.png"},
  "queries": ["first.png", "second.png"]
}
```

Use 2 to 128 distinct labels and one image per label. Input images must be at most 512 pixels per side. Use either query for a single image or queries for an ordered batch. A batch returns model and results. Handled failures produce a nonzero exit and a JSON error. Use the model field explicitly. Its default is full for backward compatibility. The Lite and full methods do not apply the Pocket review rule.

## Lite · no fitted weights

Copy [ink_lite.py](ink_lite.py) for the 80-line geometric method. It depends on NumPy and scikit-image. External libraries contain native routines. Supply 2D grayscale arrays of dtype uint8.

```python
from ink_lite import describe, classify

gallery = [describe(im) for im in reference_images]
index, costs = classify(query_image, gallery)
answer = labels[index]
```

## Full · higher accuracy on the two broader tests

Build once with `python3 build.py` on macOS or Linux with a C++17 compiler. Keep [metric.f32](metric.f32) with the source files. Costs are distances up to a constant. Lower is better and negative values are valid.

```python
from inkmatch import Gallery

g = Gallery(reference_images, labels, threads=4)
ranked = g.rank(query_image)
answer = ranked[0]["label"]
gap = ranked[1]["gap_to_best"]
```

The full CLI example `python3 recognize.py example/request.json` should return gate. The class scores are independent per query. Do not use a global assignment unless every reference is guaranteed to appear once.

## Separate clothing experiment

The [clothing implementation](fashion/README.md) uses another model and 28 × 28 inputs. It requires the 60,000 training images for reference. It does not consume the glyph weight file. See [fashion/infer.py](fashion/infer.py) for reusable scoring.

## Reproducibility

Use `python3 verify.py`, `python3 audit_followups.py` and `python3 audit_release.py` offline. Do not pass archived answers or comparator predictions to a recognizer. See [README](README.md) for fresh fitting and testing.
