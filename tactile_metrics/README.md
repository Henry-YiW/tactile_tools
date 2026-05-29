# Tactile Quality Metrics

Computes three tactile-quality metric groups from raw GelSight image
sequences. Targets the layout under `experiments/`, where every run
contains a `tactile_frames/` folder of sequential GelSight frames
(e.g. `000000.jpg` ... `001643.png`).

The primary force signal is the **lateral (shear) force proxy
\(S_t\)** — the mean displacement of the GelSight marker dots between
the current frame and a no-contact reference. This is the right
quantity for wipe / peel / drag tasks where the policy is pushing
sideways across a surface, not just pressing into it. The
normal-indentation proxy \(P_t\) is kept alongside as a diagnostic
column.

| Metric                  | Definition                                                                                                                 | Source         |
|-------------------------|----------------------------------------------------------------------------------------------------------------------------|----------------|
| Stable Contact Ratio    | Fraction of frames whose shear proxy \(S_t\) lies in a target band \([F_\text{lo}, F_\text{hi}]\).                          | [R1], [R7]     |
| Max / q95 / q99 Force   | Max, 95th- and 99th-percentile of the per-frame shear proxy \(S_t\).                                                       | [R4], [R8], [R9]|
| TV(F)                   | Total variation of \(S_t\): \(\mathrm{TV}(S)=\sum_t \lvert S_t - S_{t-1}\rvert\). Reported full-sequence and active-only. | [R2], [R3]     |

## Signals

### Shear (primary) — marker tracking

Dot centroids \(\{(x_i^0, y_i^0)\}\) are detected in the no-contact
reference \(I_0\) by connected-components on the dark-pixel mask,
filtered by blob area. For each frame \(t\), dots are re-detected the
same way and matched to the reference centroids by greedy
nearest-neighbor within `--max-match-dist`. The mean L2 displacement
across successfully matched markers is the shear proxy:

\[
S_t \;=\; \frac{1}{|\mathcal{M}_t|}\sum_{i\in\mathcal{M}_t}\sqrt{(x_i^t - x_i^0)^2 + (y_i^t - y_i^0)^2}
\]

The peak single-marker displacement is also recorded
(`S_max_marker`, columns `Smm_q95`/`Smm_q99`/`Smm_max`) — it's the
slip / peak-shear diagnostic. In the no-slip regime the magnitude of
marker motion is approximately proportional to the applied shear
force ([R9] Yuan, Li, Srinivasan, Adelson, ICRA 2015).

\(S_t\) is reported in **pixels of the working (downsampled) image**.
Multiply by `mm_per_pixel` if you've calibrated the sensor.

### Normal (diagnostic) — non-marker RGB delta

\[
D_t(x,y) = \lVert (I_t(x,y) - I_0(x,y))\,(1-M(x,y)) \rVert,
\qquad
P_t = \sum_{x,y} D_t(x,y),
\qquad
A_t = \frac{\lvert\{(x,y): D_t > \tau,\, M=0\}\rvert}{\lvert\{(x,y): M=0\}\rvert}.
\]

Pixels under the dilated marker mask \(M\) are excluded so dot motion
doesn't contaminate the normal-indentation estimate. \(P_t\) is kept
in the CSV (`P_q50`, `P_q95`, `P_q99`, `P_max`, `TV_P`,
`TV_P_per_frame`) as a diagnostic — useful for spotting "this policy
is also pressing too hard" patterns alongside the lateral story.

### Reference image \(I_0\)

Supply directly via `--ref-image` (recommended; pass twice to average
two no-contact captures and reduce noise), or estimate from the
trajectory via per-pixel median (`--ref-strategy median_sample`,
fallback).

### Stable Contact Ratio definition

A frame is *in band* iff its primary force proxy satisfies
\(F_\text{lo} \le X_t \le F_\text{hi}\), where \(X_t\) is \(S_t\)
(shear) by default and \(P_t\) (normal) if `--signal normal` is
passed. \(F_\text{lo}\) and \(F_\text{hi}\) come from `--force-low`
and `--force-high`. The Stable Contact Ratio is the fraction of
frames that are in band:

\[
\mathrm{SCR} \;=\; \frac{1}{T}\sum_t \mathbb{1}\bigl[F_\text{lo} \le X_t \le F_\text{hi}\bigr].
\]

Force-regulation interpretation: under-shear (\(S_t < F_\text{lo}\),
not enough lateral force to drive the task) and over-shear
(\(S_t > F_\text{hi}\), gel slipping or being dragged too hard) both
count against the policy. The CSV reports `below_band_ratio` and
`above_band_ratio` so you can tell which failure mode dominates.

This is the friction / shear-band analogue of the `ContactRate` proxy
from [Surface Following with GelSight,
arXiv:1912.00745](https://arxiv.org/abs/1912.00745), which similarly
rewarded keeping the contact signal in a desired band.

Optionally pass `--stable-min-frames K` to require that an in-band
frame be part of a run of at least K consecutive in-band frames before
it counts toward SCR (default `K = 1`).

### Picking F_lo / F_hi

\(S_t\) is uncalibrated and its absolute magnitude is in **pixels of
the working (downsampled) image** (typical values on this sensor: 1–25
px for the median, 30+ px for hard-pulling baselines). Two ways to
pick band edges:

**From the CSV** (no replotting). Run once with defaults
(`--force-low 0 --force-high inf`), then inspect the per-run
distribution columns:

- `S_min` / `S_q05` — the noise floor when the gel is *not* sheared
  (≈ 0.5–1 px on this sensor due to camera jitter). Set
  `--force-low` somewhere above this so still rollouts don't count.
- `S_q50_active` / `S_q95_active` — the "typical" and "high" shear
  levels while the gel is actually in contact. A reasonable band is
  `[S_q05_active * 1.2, S_q95_active * 1.1]` of a successful
  rollout, or `[S_q50_active * 0.7, S_q50_active * 1.3]` if you want
  a tighter band centred on the median.
- `S_q99` / `S_max` / `Smm_q99` / `Smm_max` — the slip / extreme-shear
  tail. Set `--force-high` just below this if you want to penalise
  over-dragging.

**From the plots**. Run with `--save-plots plots`, look at a few
successful rollouts, and pick band edges visually around the
steady-state plateau.

In both cases, iterate: run, check `below_band_ratio` /
`above_band_ratio` per policy, adjust, re-run (re-running from saved
`.npz` traces is instant — see "Iterating from saved traces" below).

If you later calibrate \(S_t\) to Newtons via a known shear-force
sweep on the same gel, set the band in Newtons instead.

## Install

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`opencv-python` and `matplotlib` are optional; the code falls back to
PIL for image I/O and skips plotting if matplotlib is not available.
JPEG decoding goes through PIL's `Image.draft` so a 3280x2464 frame
gets decoded directly at 820x616 (when `--downsample 4`) via the
JPEG DCT, which is ~10x faster than full decode + resize.

The frame iterator skips dotfiles, so macOS AppleDouble sidecars
(`._*`) on exFAT/HFS-formatted external drives are ignored
automatically.

## Usage

### Recommended: use captured no-contact reference images

If you have one or more clean no-contact captures from the same
GelSight sensor (e.g. shot before any episode), pass them with
`--ref-image`. They are averaged per-pixel and resized to the working
resolution. This is much more accurate than estimating `I_0` from the
trajectory itself, particularly for tasks where the gel is in contact
most of the time (SCR ≈ 1.0).

```bash
python compute_metrics.py \
    --root /Volumes/Henry_SSD/experiments \
    --ref-image /Volumes/Henry_SSD/reference_images/gelsight_reference_1.png \
    --ref-image /Volumes/Henry_SSD/reference_images/gelsight_reference_2.png \
    --out tactile_metrics.csv \
    --save-traces traces \
    --save-plots plots
```

If `--ref-image` is omitted the script falls back to estimating `I_0`
from the trajectory via `--ref-strategy` (default `median_sample`,
which is a per-pixel median over 30 evenly-spaced frames).

### Process specific runs

```bash
python compute_metrics.py \
    /Volumes/Henry_SSD/experiments/VTAM/20260524_211622_hard_wipe \
    /Volumes/Henry_SSD/experiments/RDP/20260522_214828_peel \
    "/Volumes/Henry_SSD/experiments/openpi/1,1/20260524_223043_pi05" \
    --root /Volumes/Henry_SSD/experiments \
    --ref-image /Volumes/Henry_SSD/reference_images/gelsight_reference_1.png \
    --ref-image /Volumes/Henry_SSD/reference_images/gelsight_reference_2.png \
    --out tactile_metrics.csv
```

When explicit run directories are supplied, only those runs are
processed; `--root` is still useful because it lets the script infer
`model` / `variant` columns from the relative path.

### Library use

```python
from pathlib import Path
from metrics import process_run, compute_metrics_from_traces

traces = process_run(
    Path("experiments/in_use/VTAM/1,1/20260524_212105_hard_wipe/tactile_frames"),
    ref_image_paths=[
        "reference_images/gelsight_reference_1.png",
        "reference_images/gelsight_reference_2.png",
    ],
)
m = compute_metrics_from_traces(traces, force_low=1.0, force_high=14.0)
print(m.stable_contact_ratio, m.S_q50, m.S_q95, m.S_max, m.TV_S_per_frame)
```

## Output CSV columns

| Column                     | Meaning                                                                  |
|----------------------------|--------------------------------------------------------------------------|
| `model`, `variant`, `run`  | Derived from the path layout under `--root`.                              |
| `run_dir`                  | Absolute run directory.                                                  |
| `num_frames`               | Total frames processed in the run.                                       |
| `valid_pixels`             | Number of non-marker pixels (after downsampling and dilation).           |
| `num_markers`              | Number of marker dots detected in the reference.                         |
| `mean_n_tracked`           | Average number of markers successfully tracked per frame (≤ `num_markers`). Drops below `num_markers` when markers move further than `--max-match-dist`. |
| **`stable_contact_ratio`** | **Stable Contact Ratio: fraction of frames with `force_low <= S_t <= force_high`.** |
| `below_band_ratio`         | Fraction with `S_t < force_low` (under-shear / not engaging).            |
| `above_band_ratio`         | Fraction with `S_t > force_high` (over-shear / slipping or dragging).    |
| `num_stable_runs`          | Number of maximal in-band runs of length `>= stable_min_frames`.         |
| `longest_stable_run`       | Length (in frames) of the longest in-band run.                           |
| `active_ratio`             | Fraction of frames with `A_t > area_thresh` (any-contact indicator).     |
| `S_min`, `S_q05`, `S_q50`  | Min / 5th-percentile / median of \(S_t\) over the whole sequence. Reads the no-shear noise floor and the typical shear level. |
| **`S_max`, `S_q95`, `S_q99`** | **Max / q95 / q99 of \(S_t\) over the whole sequence.**               |
| `S_mean`                   | Mean \(S_t\).                                                            |
| `S_*_active`               | Same quantiles restricted to active-contact frames.                      |
| `Smm_q95`, `Smm_q99`, `Smm_max` | Quantiles of the max single-marker displacement per frame; slip / peak-shear diagnostic. Saturates at `--max-match-dist`. |
| `P_q50`, `P_q95`, `P_q99`, `P_max` | Diagnostic: same quantiles for the normal-indentation proxy \(P_t\) (RGB-L2 sum). Use to see whether crushing accompanies the shear. |
| `P_q50_active`, `P_q95_active`, `P_q99_active` | Active-only \(P_t\) quantiles.                             |
| **`TV_S`, `TV_S_per_frame`** | **Total variation of \(S_t\), and per-frame.**                         |
| `TV_S_active`, `TV_S_active_per_frame` | TV of \(S_t\) summed only within active-contact runs.        |
| `TV_P`, `TV_P_per_frame`   | Diagnostic: TV of the normal proxy \(P_t\).                              |
| `signal`                   | Which signal drove SCR (`shear` or `normal`).                            |
| `force_low`, `force_high`, `stable_min_frames`, `area_thresh`, `contact_tau` | Parameter values used.            |

## Tuning the parameters

The defaults assume raw GelSight RGB frames at 3280x2464 downsampled
by 4 before processing, with ~63 black marker dots arranged in a
grid. If your scene differs in lighting or marker density inspect a
few reference images and adjust:

- `--marker-thresh` (default 60): mean-intensity threshold below which
  a pixel is considered a marker. Increase if dots aren't fully
  detected; decrease if non-marker dark regions are bleeding into the
  mask.
- `--marker-min-area` (default 50) / `--marker-max-area` (default 2000):
  blob-area filter for marker centroid detection. Set near 0.5× and
  2× the typical dot area in the working-resolution image. Verify
  `num_markers` in the CSV matches your expected dot count.
- `--max-match-dist` (default 35.0 px): maximum allowed displacement
  for nearest-neighbor matching between reference and frame
  centroids. Should be smaller than half the inter-marker spacing
  (~100 px on this sensor) to avoid cross-matching neighbors. If you
  see `mean_n_tracked` drop noticeably below `num_markers` for some
  policies, those policies are dragging the gel far enough to lose
  markers — that's itself a signal, but you may want to raise the cap.
- `--ref-strategy median_sample`: takes 30 evenly-spaced frames and
  uses their per-pixel median as \(I_0\). Use `--ref-image` instead
  whenever you have a true no-contact capture.
- `--signal shear|normal` (default `shear`): selects which signal
  drives SCR / quantile / TV columns. Both signals are always written
  to the CSV.
- `--force-low` / `--force-high`: in-band window for SCR, in the units
  of the chosen `--signal` (pixels for shear, RGB-L2 sum for normal).
  Defaults `0` / `+inf`.
- `--stable-min-frames` (default 1): minimum length of an in-band run
  for it to count toward SCR.
- `--area-thresh` (default 0.005): only used for `active_ratio` and the
  `*_active` columns; does not affect SCR.
- `--contact-tau` (default 12): per-pixel \(D_t\) value above which a
  pixel counts as in contact, for the normal-channel `active` mask.

## Reporting tips

For the proposal's main table, report per-task means and 95% CIs of:

- `stable_contact_ratio` (with `below_band_ratio` and `above_band_ratio`
  in an appendix so the failure mode is visible)
- `S_q95` and `S_q99` (or their active-window versions) for "peak
  shear", and `S_q50` / `S_q50_active` for "typical shear".
- `TV_S_active_per_frame` for smoothness (penalises oscillation only
  during contact, which is usually what the smoothness metric is meant
  to capture).
- Optionally `P_q95` / `P_q99` and `TV_P_per_frame` in an appendix to
  show whether crushing accompanies the shear.

Because \(S_t\) and \(P_t\) are uncalibrated, report them as *shear /
normal proxies* (pixels and RGB-L2 sum respectively), not Newtons.
Comparisons across policies on the same task/sensor remain meaningful.

## References

- [R1] Zheng et al., OmniVTA, arXiv:2603.19201.
- [R2] Yuan et al., VTAM, arXiv:2603.23481.
- [R3] Xue et al., Reactive Diffusion Policy, arXiv:2503.02881.
- [R4] Li et al., ForceVLA2, arXiv:2603.15169.
- [R7] Zorin et al., TacO, arXiv:2605.21976.
- [R8] Yuan, Dong & Adelson, GelSight, Sensors 17(12):2762, 2017.
- [R9] Yuan, Li, Srinivasan, Adelson, *Measurement of Shear and Slip with a GelSight Tactile Sensor*, ICRA 2015.
- Surface Following with GelSight (`ContactRate`), arXiv:1912.00745.
