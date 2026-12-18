# Iris capture quality lab

A small algorithmic scaffold for reviewing image-quality gates, simple annular
segmentation, geometry extraction, and normalization with **synthetic arrays only**.
It is an AI-assisted work sample for discussion, not a validated biometric system,
product proof of concept, or deployable authentication service.

## Run

Python 3.11+ and NumPy. No camera, network, credentials or external data.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python iris_pipeline.py
```

The demonstration generates artificial concentric regions with distinct gray
levels. It ranks a small sequence of synthetic frames. The segmentation thresholds
are specific to this artificial fixture; do not use them on actual eye images.
The synthetic array is not a real eye photograph or an identity template.

## Design

1. Measure focus with variance of the discrete Laplacian; count clipped pixels.
2. Reject unsuitable frames or pass them to a narrow toy segmenter.
3. Segment pupil and iris annulus by the artificial intensity bands.
4. Estimate pupil and outer-disc centers and equivalent-area radii.
5. Reject implausible geometry; compute usable fraction from validity mask.
6. Select a usable frame with deterministic tie-breaking and return diagnostics.
7. Use the estimated boundaries to sample a small polar array in memory with a
   validity mask. This is geometry illustration only, not biometric encoding.

No identity matching, enrollment, PAD classifier, live acquisition, third-party
identity integration, or data transfer. The PAD status is always NOT_EVALUATED.
Do not treat image quality as proof of liveness. The toy circle model is not robust
to off-axis views, severe occlusion, or complex real-world illumination.

## Review and evaluation

The included tests check synthetic focus changes, clipping, ROI validity,
localization against known geometry, mask exclusion, normalizing shape,
invalid inputs and empty-sequence handling. They do not measure real
segmentation, capture or presentation-attack performance. Thresholds are
illustrative and must not be treated as device specifications.

Real evaluation would require separately authorized data, subject/session/sensor
disjoint splits, annotated masks, calibrated operating points and independent
security and privacy review. This repository has no dependency on a government
identity service and contains no such integration.
