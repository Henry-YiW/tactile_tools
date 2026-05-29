"""Tactile quality metrics for GelSight image sequences.

Computes three metric groups requested in the short proposal, using
**marker (dot) displacement** as the primary force signal:

1. Stable Contact Ratio (SCR)
   Fraction of frames whose mean marker displacement S_t lies in the
   target band [force_low, force_high]. Captures whether the policy
   applies enough lateral (shear) force to do useful work without
   slipping or crushing.

2. Max / q95 / q99 Force
   Quantiles of the per-frame mean marker displacement S_t. The
   magnitude of dot motion is proportional to the applied shear force
   in the no-slip regime ([R9] Yuan, Li, Srinivasan, Adelson, ICRA
   2015 -- "Measurement of Shear and Slip with a GelSight Tactile
   Sensor").

3. TV(F) - Total variation of the shear signal
   TV(S) = sum_t |S_t - S_{t-1}|. Reported full-sequence and over
   active-contact runs.

The normal-indentation proxy P_t (sum of per-pixel RGB-L2 distance
over non-marker pixels) is kept alongside as a secondary signal -- it
diagnoses whether a policy is *pressing* hard (P_t) regardless of
whether it is *dragging* hard (S_t). For wipe / peel / drag-style
tasks the lateral S_t is the relevant load.

Marker tracking: dot centroids are detected in the reference image
via connected components on the marker mask (filtered by blob area).
For each frame the dots are re-detected the same way and matched to
the reference centroids by nearest-neighbor within ``max_match_dist``
pixels (downsampled image). The mean L2 displacement across
successfully matched markers becomes S_t. The max single-marker
displacement is recorded separately as a slip / peak-shear proxy.
"""

from __future__ import annotations

import dataclasses
import os
import sys
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

try:
    import cv2  # type: ignore
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False

from PIL import Image


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


# ---------------------------------------------------------------------------
# Frame I/O
# ---------------------------------------------------------------------------


def list_frames(folder: os.PathLike | str) -> List[Path]:
    """Return image files inside ``folder`` sorted by filename.

    Skips dotfiles (including macOS ``._*`` AppleDouble metadata
    sidecars, which appear on exFAT/HFS volumes mounted on macOS).
    """
    folder = Path(folder)
    frames = [
        p for p in folder.iterdir()
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTS
        and not p.name.startswith(".")
    ]
    frames.sort(key=lambda p: p.name)
    return frames


def load_frame(path: os.PathLike | str, downsample: int = 1) -> np.ndarray:
    """Load an image as a float32 RGB array, optionally downsampled.

    For JPEG inputs we use PIL's ``Image.draft`` to ask the decoder for
    a reduced-resolution decode (the JPEG DCT can produce 1/2, 1/4, or
    1/8 sized images very cheaply). This is dramatically faster than
    decoding the full 3280x2464 image and then resizing, especially on
    spinning or external drives.
    """
    path_str = str(path)
    suffix = os.path.splitext(path_str)[1].lower()

    if suffix in (".jpg", ".jpeg") and downsample and downsample > 1:
        with Image.open(path_str) as im:
            w, h = im.size
            target_w = max(1, w // downsample)
            target_h = max(1, h // downsample)
            im.draft("RGB", (target_w, target_h))
            im_rgb = im.convert("RGB")
            dw, dh = im_rgb.size
            if (dw, dh) != (target_w, target_h):
                im_rgb = im_rgb.resize((target_w, target_h), Image.BILINEAR)
            return np.asarray(im_rgb, dtype=np.float32)

    if _HAS_CV2:
        img = cv2.imread(path_str, cv2.IMREAD_COLOR)
        if img is None:
            img = np.array(Image.open(path_str).convert("RGB"))
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = np.array(Image.open(path_str).convert("RGB"))

    if downsample and downsample > 1:
        h, w = img.shape[:2]
        new_w = max(1, w // downsample)
        new_h = max(1, h // downsample)
        if _HAS_CV2:
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img = np.array(
                Image.fromarray(img).resize((new_w, new_h), Image.BILINEAR)
            )
    return img.astype(np.float32)


# ---------------------------------------------------------------------------
# Reference image and marker mask
# ---------------------------------------------------------------------------


def compute_reference(
    frame_paths: Sequence[Path],
    strategy: str = "median_sample",
    n: int = 30,
    downsample: int = 4,
) -> np.ndarray:
    """Estimate a no-contact reference image I_0 from the trajectory.

    Strategies:
      - ``first``: use the first frame as the reference.
      - ``median_first``: per-pixel median of the first ``n`` frames.
      - ``median_sample``: per-pixel median of ``n`` evenly spaced frames
        sampled from the whole trajectory.

    Prefer :func:`load_reference_images` when you have captured no-contact
    images.
    """
    if len(frame_paths) == 0:
        raise ValueError("No frames provided for reference computation")

    if strategy == "first":
        return load_frame(frame_paths[0], downsample=downsample)

    if strategy == "median_first":
        sel = frame_paths[: min(n, len(frame_paths))]
    elif strategy == "median_sample":
        if len(frame_paths) <= n:
            sel = list(frame_paths)
        else:
            idx = np.linspace(0, len(frame_paths) - 1, num=n).round().astype(int)
            sel = [frame_paths[i] for i in idx]
    else:
        raise ValueError(f"Unknown reference strategy: {strategy}")

    stack = np.stack([load_frame(p, downsample=downsample) for p in sel], axis=0)
    return np.median(stack, axis=0).astype(np.float32)


def load_reference_images(
    paths: Sequence[os.PathLike | str],
    target_shape: Tuple[int, int],
) -> np.ndarray:
    """Build a no-contact reference I_0 from one or more captured images.

    Multiple images are averaged per-pixel (lower noise). Each is
    resized to ``target_shape = (H, W)`` if needed.
    """
    if not paths:
        raise ValueError("At least one reference image path is required")
    target_h, target_w = target_shape
    refs = []
    for p in paths:
        with Image.open(str(p)) as im:
            im_rgb = im.convert("RGB")
            if im_rgb.size != (target_w, target_h):
                im_rgb = im_rgb.resize((target_w, target_h), Image.BILINEAR)
            refs.append(np.asarray(im_rgb, dtype=np.float32))
    stack = np.stack(refs, axis=0)
    return stack.mean(axis=0)


def compute_marker_mask(
    ref: np.ndarray,
    thresh: int = 60,
    dilate: int = 3,
) -> np.ndarray:
    """Boolean mask of marker dots used to *exclude* them from D_t.

    GelSight markers are black dots. We threshold by mean intensity and
    dilate slightly so the marker halo is also excluded from the normal
    deformation signal.
    """
    gray = ref.mean(axis=-1)
    mask = (gray < thresh).astype(np.uint8)
    if dilate > 0:
        if _HAS_CV2:
            kernel = np.ones((dilate, dilate), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        else:
            mask = _np_dilate(mask, dilate)
    return mask.astype(bool)


def _np_dilate(mask: np.ndarray, size: int) -> np.ndarray:
    """Fallback rectangular dilation using only numpy."""
    out = mask.copy()
    r = size // 2
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dy == 0 and dx == 0:
                continue
            shifted = np.roll(mask, (dy, dx), axis=(0, 1))
            out = np.maximum(out, shifted)
    return out


# ---------------------------------------------------------------------------
# Marker centroid detection and tracking (shear / lateral-force signal)
# ---------------------------------------------------------------------------


def detect_marker_centroids(
    img: np.ndarray,
    thresh: int = 60,
    min_area: int = 50,
    max_area: int = 2000,
) -> np.ndarray:
    """Detect dot centroids in an image. Returns (N, 2) float (x, y) array.

    Uses connected-components on the dark-pixel mask, then filters by
    blob area to keep dot-like components and reject noise and the
    large gel-edge ring.
    """
    if not _HAS_CV2:
        raise RuntimeError(
            "Marker tracking requires opencv-python "
            "(pip install opencv-python or opencv-python-headless)."
        )
    gray = img.mean(axis=-1)
    mask = (gray < thresh).astype(np.uint8)
    num_labels, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels < 2:
        return np.zeros((0, 2), dtype=np.float32)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = (areas >= min_area) & (areas <= max_area)
    return cents[1:][keep].astype(np.float32)


def track_markers(
    frame: np.ndarray,
    ref_centroids: np.ndarray,
    thresh: int = 60,
    min_area: int = 50,
    max_area: int = 2000,
    max_match_dist: float = 35.0,
) -> np.ndarray:
    """Match each reference centroid to its nearest detected centroid in
    ``frame``.

    Returns a ``(N, 2)`` array of (dx, dy) displacements (in pixels of
    the working/downsampled image). Unmatched (out-of-range) markers
    get NaN.
    """
    if len(ref_centroids) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    cents = detect_marker_centroids(frame, thresh=thresh,
                                    min_area=min_area, max_area=max_area)
    disps = np.full((len(ref_centroids), 2), np.nan, dtype=np.float32)
    if len(cents) == 0:
        return disps
    # Vectorized nearest-neighbor match.
    # diff[i, j] = ref_centroids[i] - cents[j]; shape (N_ref, N_det, 2).
    diff = ref_centroids[:, None, :] - cents[None, :, :]
    d2 = (diff ** 2).sum(axis=-1)  # (N_ref, N_det)
    j = np.argmin(d2, axis=1)      # (N_ref,)
    dmin = np.sqrt(d2[np.arange(len(ref_centroids)), j])
    matched = dmin <= max_match_dist
    disps[matched] = cents[j[matched]] - ref_centroids[matched]
    return disps


def shear_stats(disps: np.ndarray) -> Tuple[float, float, int]:
    """Reduce a per-marker displacement array to (S_t, S_max_marker, n_tracked).

    - S_t            = mean ||disp|| over tracked markers.
    - S_max_marker   = max  ||disp|| over tracked markers.
    - n_tracked      = number of markers with a valid (non-NaN) displacement.
    """
    if disps.size == 0:
        return 0.0, 0.0, 0
    valid = ~np.isnan(disps[:, 0])
    if not valid.any():
        return 0.0, 0.0, 0
    mags = np.linalg.norm(disps[valid], axis=1)
    return float(mags.mean()), float(mags.max()), int(valid.sum())


# ---------------------------------------------------------------------------
# Per-frame deformation and contact (normal-indentation proxy)
# ---------------------------------------------------------------------------


def frame_deformation(
    frame: np.ndarray,
    ref: np.ndarray,
    marker_mask: np.ndarray,
) -> np.ndarray:
    """Per-pixel deformation magnitude D_t = ||(I_t - I_0) * (1 - M)||."""
    diff = frame - ref
    d = np.sqrt(np.einsum("ijk,ijk->ij", diff, diff))
    d = d * (~marker_mask)
    return d


def per_frame_normal_signals(
    frame: np.ndarray,
    ref: np.ndarray,
    marker_mask: np.ndarray,
    contact_tau: float,
    valid_pixels: int,
) -> Tuple[float, float, float]:
    """Return (P_t, A_t, max_local_D)."""
    d = frame_deformation(frame, ref, marker_mask)
    contact = d > contact_tau
    P_t = float(d.sum())
    A_t = float(contact.sum()) / max(valid_pixels, 1)
    max_d = float(d.max())
    return P_t, A_t, max_d


# ---------------------------------------------------------------------------
# Run processing
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RunTraces:
    """Per-frame traces extracted from one run."""

    frame_names: List[str]
    # Shear / lateral-force signal (primary)
    S: np.ndarray            # (T,)  mean marker displacement magnitude (px)
    S_max_marker: np.ndarray # (T,)  max single-marker displacement (px)
    n_tracked: np.ndarray    # (T,)  number of successfully matched markers
    # Normal-indentation signal (secondary / diagnostic)
    P: np.ndarray            # (T,)
    A: np.ndarray            # (T,)
    max_local_D: np.ndarray  # (T,)
    # Static
    valid_pixels: int
    num_markers: int
    contact_tau: float
    ref_strategy: str
    downsample: int


def process_run(
    folder: os.PathLike | str,
    downsample: int = 4,
    ref_strategy: str = "median_sample",
    ref_n: int = 30,
    ref_image_paths: Optional[Sequence[os.PathLike | str]] = None,
    marker_thresh: int = 60,
    marker_dilate: int = 3,
    marker_min_area: int = 50,
    marker_max_area: int = 2000,
    max_match_dist: float = 35.0,
    contact_tau: float = 12.0,
    progress: Optional[callable] = None,
) -> RunTraces:
    """Process one ``tactile_frames`` folder and return per-frame traces.

    Tracks marker dots from a no-contact reference and records their
    mean and max displacement per frame as the shear signal S_t. Also
    records the normal-indentation proxy P_t as a secondary signal.
    """
    frame_paths = list_frames(folder)
    if len(frame_paths) == 0:
        raise ValueError(f"No image frames found in {folder}")

    if ref_image_paths:
        probe = load_frame(frame_paths[0], downsample=downsample)
        ref = load_reference_images(ref_image_paths, probe.shape[:2])
        ref_strategy = f"images:{len(ref_image_paths)}"
    else:
        ref = compute_reference(
            frame_paths,
            strategy=ref_strategy,
            n=ref_n,
            downsample=downsample,
        )
    mask = compute_marker_mask(ref, thresh=marker_thresh, dilate=marker_dilate)
    valid_pixels = int((~mask).sum())

    ref_centroids = detect_marker_centroids(
        ref, thresh=marker_thresh,
        min_area=marker_min_area, max_area=marker_max_area,
    )
    num_markers = int(len(ref_centroids))
    if num_markers == 0:
        raise RuntimeError(
            "No markers detected in the reference image. "
            "Check --marker-thresh and the reference quality."
        )

    T = len(frame_paths)
    S = np.zeros(T, dtype=np.float64)
    S_mm = np.zeros(T, dtype=np.float64)
    n_tr = np.zeros(T, dtype=np.int32)
    P = np.zeros(T, dtype=np.float64)
    A = np.zeros(T, dtype=np.float64)
    Dmax = np.zeros(T, dtype=np.float64)
    names = [p.name for p in frame_paths]

    for i, p in enumerate(frame_paths):
        img = load_frame(p, downsample=downsample)
        # Shear signal
        disps = track_markers(
            img, ref_centroids,
            thresh=marker_thresh,
            min_area=marker_min_area, max_area=marker_max_area,
            max_match_dist=max_match_dist,
        )
        S[i], S_mm[i], n_tr[i] = shear_stats(disps)
        # Normal signal
        P[i], A[i], Dmax[i] = per_frame_normal_signals(
            img, ref, mask, contact_tau=contact_tau, valid_pixels=valid_pixels
        )
        if progress is not None:
            progress(i + 1, T)

    return RunTraces(
        frame_names=names,
        S=S,
        S_max_marker=S_mm,
        n_tracked=n_tr,
        P=P,
        A=A,
        max_local_D=Dmax,
        valid_pixels=valid_pixels,
        num_markers=num_markers,
        contact_tau=contact_tau,
        ref_strategy=ref_strategy,
        downsample=downsample,
    )


# ---------------------------------------------------------------------------
# Metric computation
# ---------------------------------------------------------------------------


def _runs_of_true(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (start, end_exclusive) tuples for True-valued runs."""
    if mask.size == 0:
        return []
    padded = np.concatenate(([False], mask.astype(bool), [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


@dataclasses.dataclass
class TactileMetrics:
    num_frames: int
    valid_pixels: int
    num_markers: int

    # Stable Contact Ratio -- on S_t (shear) by default.
    stable_contact_ratio: float
    below_band_ratio: float
    above_band_ratio: float
    num_stable_runs: int
    longest_stable_run: int

    # Auxiliary "any-contact" indicator (drives the *_active columns).
    active_ratio: float

    # Shear (mean marker displacement) -- primary
    S_min: float
    S_q05: float
    S_q50: float
    S_q95: float
    S_q99: float
    S_max: float
    S_mean: float
    S_min_active: float
    S_q05_active: float
    S_q50_active: float
    S_q95_active: float
    S_q99_active: float
    S_max_active: float
    # Peak single-marker displacement (slip / max local shear)
    Smm_q95: float
    Smm_q99: float
    Smm_max: float

    # Normal-indentation proxy -- secondary / diagnostic
    P_q50: float
    P_q95: float
    P_q99: float
    P_max: float
    P_q50_active: float
    P_q95_active: float
    P_q99_active: float

    # Total variation of S (shear smoothness)
    TV_S: float
    TV_S_per_frame: float
    TV_S_active: float
    TV_S_active_per_frame: float
    # Total variation of P (normal smoothness, diagnostic)
    TV_P: float
    TV_P_per_frame: float

    # Tracking quality
    mean_n_tracked: float

    # Parameters
    force_low: float
    force_high: float
    stable_min_frames: int
    area_thresh: float
    contact_tau: float
    signal: str  # "shear" or "normal"

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def compute_metrics_from_traces(
    traces: RunTraces,
    force_low: float = 0.0,
    force_high: float = float("inf"),
    stable_min_frames: int = 1,
    area_thresh: float = 0.005,
    signal: str = "shear",
) -> TactileMetrics:
    """Compute SCR / quantile / TV metrics.

    ``signal`` selects which per-frame signal drives the in-band SCR,
    quantiles, and TV:
      - ``"shear"`` (default): use S_t (mean marker displacement).
      - ``"normal"``: use P_t (normal-indentation proxy).

    The CSV always contains both shear and normal columns. Only the
    SCR/TV that depend on ``[force_low, force_high]`` change with this
    flag.
    """
    S = traces.S
    Smm = traces.S_max_marker
    P = traces.P
    A = traces.A
    T = len(S)

    if signal == "shear":
        primary = S
    elif signal == "normal":
        primary = P
    else:
        raise ValueError(f"Unknown signal {signal!r}; use 'shear' or 'normal'.")

    in_band = (primary >= force_low) & (primary <= force_high)
    runs = _runs_of_true(in_band)
    stable = np.zeros(T, dtype=bool)
    longest = 0
    for start, end in runs:
        length = end - start
        if length > longest:
            longest = length
        if length >= stable_min_frames:
            stable[start:end] = True

    scr = float(stable.mean()) if T > 0 else 0.0
    below_ratio = float((primary < force_low).mean()) if T > 0 else 0.0
    above_ratio = float((primary > force_high).mean()) if T > 0 else 0.0
    num_runs = sum(1 for s, e in runs if e - s >= stable_min_frames)

    active = A > area_thresh
    active_ratio = float(active.mean()) if T > 0 else 0.0
    active_runs = _runs_of_true(active)

    def _q(arr, q):
        return float(np.percentile(arr, q)) if arr.size else 0.0

    if T > 0:
        S_min, S_q05, S_q50 = float(S.min()), _q(S, 5), _q(S, 50)
        S_q95, S_q99, S_max = _q(S, 95), _q(S, 99), float(S.max())
        S_mean = float(S.mean())
        Smm_q95, Smm_q99, Smm_max = _q(Smm, 95), _q(Smm, 99), float(Smm.max())
        P_q50, P_q95, P_q99, P_max = _q(P, 50), _q(P, 95), _q(P, 99), float(P.max())
    else:
        S_min = S_q05 = S_q50 = S_q95 = S_q99 = S_max = S_mean = 0.0
        Smm_q95 = Smm_q99 = Smm_max = 0.0
        P_q50 = P_q95 = P_q99 = P_max = 0.0

    if active.any():
        S_act = S[active]
        P_act = P[active]
        S_min_a, S_q05_a, S_q50_a = float(S_act.min()), _q(S_act, 5), _q(S_act, 50)
        S_q95_a, S_q99_a, S_max_a = _q(S_act, 95), _q(S_act, 99), float(S_act.max())
        P_q50_a, P_q95_a, P_q99_a = _q(P_act, 50), _q(P_act, 95), _q(P_act, 99)
    else:
        S_min_a = S_q05_a = S_q50_a = S_q95_a = S_q99_a = S_max_a = 0.0
        P_q50_a = P_q95_a = P_q99_a = 0.0

    tv_s = float(np.abs(np.diff(S)).sum()) if T > 1 else 0.0
    tv_s_per_frame = tv_s / max(T - 1, 1)
    tv_p = float(np.abs(np.diff(P)).sum()) if T > 1 else 0.0
    tv_p_per_frame = tv_p / max(T - 1, 1)

    tv_s_active = 0.0
    active_diff_count = 0
    for start, end in active_runs:
        if end - start >= 2:
            tv_s_active += float(np.abs(np.diff(S[start:end])).sum())
            active_diff_count += end - start - 1
    tv_s_active_per_frame = (
        tv_s_active / active_diff_count if active_diff_count > 0 else 0.0
    )

    return TactileMetrics(
        num_frames=T,
        valid_pixels=traces.valid_pixels,
        num_markers=traces.num_markers,
        stable_contact_ratio=scr,
        below_band_ratio=below_ratio,
        above_band_ratio=above_ratio,
        num_stable_runs=num_runs,
        longest_stable_run=longest,
        active_ratio=active_ratio,
        S_min=S_min, S_q05=S_q05, S_q50=S_q50,
        S_q95=S_q95, S_q99=S_q99, S_max=S_max, S_mean=S_mean,
        S_min_active=S_min_a, S_q05_active=S_q05_a, S_q50_active=S_q50_a,
        S_q95_active=S_q95_a, S_q99_active=S_q99_a, S_max_active=S_max_a,
        Smm_q95=Smm_q95, Smm_q99=Smm_q99, Smm_max=Smm_max,
        P_q50=P_q50, P_q95=P_q95, P_q99=P_q99, P_max=P_max,
        P_q50_active=P_q50_a, P_q95_active=P_q95_a, P_q99_active=P_q99_a,
        TV_S=tv_s, TV_S_per_frame=tv_s_per_frame,
        TV_S_active=tv_s_active, TV_S_active_per_frame=tv_s_active_per_frame,
        TV_P=tv_p, TV_P_per_frame=tv_p_per_frame,
        mean_n_tracked=float(traces.n_tracked.mean()) if T > 0 else 0.0,
        force_low=force_low,
        force_high=force_high,
        stable_min_frames=stable_min_frames,
        area_thresh=area_thresh,
        contact_tau=traces.contact_tau,
        signal=signal,
    )


__all__ = [
    "IMAGE_EXTS",
    "list_frames",
    "load_frame",
    "compute_reference",
    "load_reference_images",
    "compute_marker_mask",
    "detect_marker_centroids",
    "track_markers",
    "shear_stats",
    "frame_deformation",
    "per_frame_normal_signals",
    "process_run",
    "RunTraces",
    "TactileMetrics",
    "compute_metrics_from_traces",
]
