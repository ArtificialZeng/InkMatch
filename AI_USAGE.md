# Calling InkMatch from another agent

Use this tool for isolated dark line symbols on a light background. It compares against user-supplied examples. It does not transcribe pages, segment handwriting, recognize meaning, handle color photographs, or identify writers. It always returns a nearest class even for an unknown symbol. Treat a tie or small gap as a reason for human review. Gaps are uncalibrated.

## Simple Python use

Copy just `ink_lite.py` for the geometric method. Supply 2D grayscale uint8 arrays, black ink, white paper, ideally about 105 by 105 pixels. Crop other marks away. Keep the entire symbol and aspect ratio. The input limit is 512 pixels per side. NumPy and scikit-image are required. No training archive, model file, compiled project code or runtime API key is needed. Dependencies include native numerical routines.

```python
from ink_lite import describe, classify

# reference_images and query_image are 2-D uint8 arrays.
gallery = [describe(im) for im in reference_images]
index, costs = classify(query_image, gallery)
answer = labels[index]
```

## Scored method

Use this project directory on Python's import path. Run `python3 build.py` once on Linux or macOS with a C++17 compiler. Use one Gallery per reference set to reuse descriptors and context. Use 2–128 unique examples, preferably 20 as evaluated. Each query is independent. A shared-library batch limit applies. The scorer uses a 544-byte vector plus the input gallery.

```python
from inkmatch import Gallery

g = Gallery(reference_images, labels, threads=4)
ranked = g.rank(query_image)
answer = ranked[0]["label"]
gap = ranked[1]["gap_to_best"]
```

## Command and JSON

Run `python3 recognize.py example/request.json`. Paths in a request file are relative to that file. With no argument it reads stdin and resolves paths from the working directory. Use only trusted local file paths. Do not serve this CLI directly to untrusted users.

```json
{"gallery":{"triangle":"a.png","diamond":"b.png"},"query":"unknown.png"}
```

The CLI emits a JSON object containing label, gap and ranking. Each entry has label, cost and gap_to_best. Lower cost is better, negative costs are valid. Failure returns a nonzero exit and an error object for handled input and loading errors. The JSON example included on disk should return gate. Labels need not be real letters.

## Reproducibility

Use `python3 verify.py` to check the archived evidence locally. See README.md for full inference and fitting. Do not send archived outputs to the matcher. The one-to-one assignment diagnostic is valid only when each reference is known to occur exactly once. Never use it for arbitrary streams.
