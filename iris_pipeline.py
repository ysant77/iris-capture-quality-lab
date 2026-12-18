"""Synthetic-only iris quality and geometry scaffold. No biometric decisions."""
from dataclasses import dataclass
import json
import numpy as np


@dataclass(frozen=True)
class Circle:
    x: float
    y: float
    r: float


@dataclass(frozen=True)
class Quality:
    focus: float
    clipped: float


@dataclass(frozen=True)
class Segmentation:
    pupil: np.ndarray
    iris: np.ndarray
    usable: np.ndarray


@dataclass(frozen=True)
class FrameResult:
    index: int
    quality: Quality
    accepted: bool
    reason: str
    usable_fraction: float = 0.0
    pupil: Circle | None = None
    outer: Circle | None = None
    pad_status: str = "NOT_EVALUATED"


def validated(image: np.ndarray) -> np.ndarray:
    a = np.asarray(image, dtype=float)
    if a.ndim != 2 or min(a.shape) < 8:
        raise ValueError("Expected a grayscale array of at least 8 x 8.")
    if not np.all(np.isfinite(a)) or np.any((a < 0) | (a > 1)):
        raise ValueError("Expected finite intensities in [0, 1].")
    return a


def assess_quality(image: np.ndarray) -> Quality:
    a = validated(image)
    lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2]
           + a[1:-1, 2:] - 4 * a[1:-1, 1:-1])
    return Quality(float(lap.var()), float(((a <= .01) | (a >= .99)).mean()))


def toy_segment(image: np.ndarray, valid: np.ndarray) -> Segmentation:
    """Threshold artificial gray bands, not real iris imagery."""
    a = validated(image)
    if valid.shape != a.shape or valid.dtype != np.bool_:
        raise ValueError("Validity mask must be Boolean and match image shape.")
    pupil = a < .24
    iris = (a >= .24) & (a < .70)
    return Segmentation(pupil, iris, iris & valid)


def circle_from_mask(mask: np.ndarray) -> Circle:
    y, x = np.nonzero(mask)
    if x.size == 0:
        raise ValueError("Empty region.")
    return Circle(float(x.mean()), float(y.mean()), float(np.sqrt(x.size / np.pi)))


def localize(seg: Segmentation) -> tuple[Circle, Circle]:
    p = circle_from_mask(seg.pupil)
    outer = circle_from_mask(seg.pupil | seg.iris)
    if p.r < 2 or outer.r <= p.r or np.hypot(p.x - outer.x, p.y - outer.y) + p.r >= outer.r:
        raise ValueError("Inconsistent nested boundaries.")
    h, w = seg.pupil.shape
    if not (outer.r <= outer.x <= w - 1 - outer.r and
            outer.r <= outer.y <= h - 1 - outer.r):
        raise ValueError("Outer region exceeds the frame.")
    return p, outer


def normalize(image: np.ndarray, seg: Segmentation, pupil: Circle, outer: Circle,
              radial: int = 16, angular: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Sample the toy annulus with nearest-neighbor interpolation and validity."""
    a = validated(image)
    if radial < 2 or angular < 4:
        raise ValueError("Insufficient sampling resolution.")
    theta = np.linspace(0, 2 * np.pi, angular, endpoint=False)[None, :]
    rho = ((np.arange(radial) + .5) / radial)[:, None]
    x = (1-rho)*(pupil.x+pupil.r*np.cos(theta)) + rho*(outer.x+outer.r*np.cos(theta))
    y = (1-rho)*(pupil.y+pupil.r*np.sin(theta)) + rho*(outer.y+outer.r*np.sin(theta))
    xi, yi = np.rint(x).astype(int), np.rint(y).astype(int)
    inside = (xi >= 0) & (xi < a.shape[1]) & (yi >= 0) & (yi < a.shape[0])
    xi, yi = np.clip(xi, 0, a.shape[1]-1), np.clip(yi, 0, a.shape[0]-1)
    valid = inside & seg.usable[yi, xi]
    return np.where(valid, a[yi, xi], 0.0), valid


def process_frame(index: int, image: np.ndarray, valid: np.ndarray) -> FrameResult:
    q = assess_quality(image)
    if q.clipped > .10:
        return FrameResult(index, q, False, "clipping")
    if q.focus < .001:
        return FrameResult(index, q, False, "low_focus")
    seg = toy_segment(image, valid)
    try:
        pupil, outer = localize(seg)
    except ValueError:
        return FrameResult(index, q, False, "geometry")
    fraction = float(seg.usable.sum() / seg.iris.sum()) if seg.iris.any() else 0.
    if fraction < .65:
        return FrameResult(index, q, False, "occlusion", fraction, pupil, outer)
    return FrameResult(index, q, True, "synthetic_quality_pass", fraction, pupil, outer)


def select_frame(results: list[FrameResult]) -> FrameResult | None:
    eligible = [r for r in results if r.accepted]
    return max(eligible, key=lambda r: (r.usable_fraction, r.quality.focus, -r.index),
               default=None)


def fixture(seed: int = 7) -> tuple[np.ndarray, np.ndarray, Circle, Circle]:
    """Known geometry, synthetic contrast, no person or real biometric data."""
    y, x = np.indices((96, 112))
    p, outer = Circle(54., 45., 12.), Circle(56., 47., 30.)
    pupil = ((x-p.x)**2 + (y-p.y)**2) <= p.r**2
    disc = ((x-outer.x)**2 + (y-outer.y)**2) <= outer.r**2
    a = np.full(x.shape, .84)
    rng = np.random.default_rng(seed)
    a[disc & ~pupil] = rng.uniform(.38, .60, size=int((disc & ~pupil).sum()))
    a[pupil] = .10
    return a, np.ones(a.shape, dtype=bool), p, outer


def blur(image: np.ndarray, iterations: int = 12) -> np.ndarray:
    a = validated(image).copy()
    for _ in range(iterations):
        b = np.pad(a, 1, mode="edge")
        a = (b[1:-1, 1:-1] + b[:-2, 1:-1] + b[2:, 1:-1]
             + b[1:-1, :-2] + b[1:-1, 2:]) / 5
    return a


if __name__ == "__main__":
    image, valid, _, _ = fixture()
    frames = [blur(image), image, np.ones_like(image)]
    results = [process_frame(i, a, valid) for i, a in enumerate(frames)]
    best = select_frame(results)
    print(json.dumps({
        "scope": "synthetic_only",
        "frames": [{"index": r.index, "accepted": r.accepted, "reason": r.reason,
                    "focus": r.quality.focus, "clipped": r.quality.clipped,
                    "usable_fraction": r.usable_fraction} for r in results],
        "selected_index": best.index if best is not None else None,
        "pad_status": "NOT_EVALUATED"
    }, indent=2))
