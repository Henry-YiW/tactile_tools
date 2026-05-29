#!/usr/bin/env python3
"""Compute tactile quality metrics for one or more GelSight runs.

Usage examples:

  # Compute metrics for every tactile_frames folder under experiments/
  python compute_metrics.py --root ../../experiments --out metrics.csv

  # Compute metrics for a specific list of runs
  python compute_metrics.py \
      ../../experiments/VTAM/20260524_211622_hard_wipe \
      ../../experiments/RDP/20260522_214828_peel \
      --out metrics.csv

  # Save per-frame traces and a force-trace plot per run
  python compute_metrics.py --root ../../experiments \
      --out metrics.csv --save-traces traces --save-plots plots
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import List, Optional

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from metrics import (  # noqa: E402
    RunTraces,
    TactileMetrics,
    compute_metrics_from_traces,
    list_frames,
    process_run,
)


# ---------------------------------------------------------------------------
# Run discovery
# ---------------------------------------------------------------------------


def discover_runs(root: Path) -> List[Path]:
    """Find every directory that contains a tactile_frames/ subfolder.

    Returns the *parent* run directory (which contains tactile_frames/),
    so we can also derive a model name from its grandparent.
    """
    runs: List[Path] = []
    for tf in root.rglob("tactile_frames"):
        if not tf.is_dir():
            continue
        if not any(p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
                   for p in tf.iterdir() if p.is_file()):
            continue
        runs.append(tf.parent)
    runs.sort()
    return runs


def derive_labels(run_dir: Path, root: Optional[Path]) -> dict:
    """Best-effort extraction of model / variant / run name from the path."""
    run_name = run_dir.name
    model = ""
    variant = ""
    if root is not None:
        try:
            rel = run_dir.relative_to(root)
            parts = rel.parts
            if len(parts) >= 1:
                model = parts[0]
            if len(parts) >= 3:
                variant = parts[1]
        except ValueError:
            pass
    return {"model": model, "variant": variant, "run": run_name}


# ---------------------------------------------------------------------------
# Plot helper (matplotlib is optional)
# ---------------------------------------------------------------------------


def maybe_save_plot(traces: RunTraces, out_path: Path, title: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(traces.S, color="tab:red", lw=1.0, label="S_t (mean disp.)")
    axes[0].plot(traces.S_max_marker, color="tab:pink", lw=0.7,
                 alpha=0.7, label="max marker disp.")
    axes[0].set_ylabel("shear (px)")
    axes[0].set_title(title)
    axes[0].legend(loc="upper right", fontsize=8)
    axes[1].plot(traces.P, color="tab:blue", lw=1.0)
    axes[1].set_ylabel("P_t (normal proxy)")
    axes[2].plot(traces.A, color="tab:orange", lw=1.0)
    axes[2].set_ylabel("A_t (contact area)")
    axes[2].set_xlabel("frame index")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "run_dirs",
        nargs="*",
        type=Path,
        help="Run directories that each contain a tactile_frames/ subfolder. "
             "If omitted, --root is used to discover runs.",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Root experiments folder; we recurse to find tactile_frames/ dirs.",
    )
    p.add_argument("--out", type=Path, default=Path("tactile_metrics.csv"),
                   help="Output CSV path.")
    p.add_argument("--out-json", type=Path, default=None,
                   help="Optional JSON output path with full metric records.")
    p.add_argument("--save-traces", type=Path, default=None,
                   help="Directory to save per-run P_t / A_t traces as .npz.")
    p.add_argument("--save-plots", type=Path, default=None,
                   help="Directory to save per-run trace plots as .png.")

    # Image-processing parameters
    p.add_argument("--downsample", type=int, default=4,
                   help="Spatial downsample factor (default: 4 -> 820x616 from 3280x2464).")
    p.add_argument("--ref-image", type=Path, action="append", default=None,
                   metavar="PATH",
                   help="Captured no-contact reference image (PNG/JPEG). May be "
                        "supplied multiple times; the images are averaged. When "
                        "provided, overrides --ref-strategy / --ref-n.")
    p.add_argument("--ref-strategy", type=str, default="median_sample",
                   choices=["first", "median_first", "median_sample"],
                   help="How to estimate the no-contact reference image I_0 "
                        "when --ref-image is not provided.")
    p.add_argument("--ref-n", type=int, default=30,
                   help="Number of frames used to estimate the reference "
                        "when --ref-image is not provided.")
    p.add_argument("--marker-thresh", type=int, default=60,
                   help="Mean-intensity threshold for marker (black dot) mask.")
    p.add_argument("--marker-dilate", type=int, default=3,
                   help="Dilation kernel size for the marker exclusion mask.")
    p.add_argument("--marker-min-area", type=int, default=50,
                   help="Min connected-component area (pixels) to count as a marker. "
                        "Set near half the typical dot area.")
    p.add_argument("--marker-max-area", type=int, default=2000,
                   help="Max connected-component area (pixels) to count as a marker. "
                        "Filters out the large gel-edge ring and any merged "
                        "two-dot blobs. Set to ~2x the typical dot area.")
    p.add_argument("--max-match-dist", type=float, default=35.0,
                   help="Maximum marker displacement (in downsampled-image pixels) "
                        "for nearest-neighbor matching across frames. Markers "
                        "moving more than this are dropped from S_t for that frame.")
    p.add_argument("--contact-tau", type=float, default=12.0,
                   help="Per-pixel deformation threshold (on 0-255 RGB L2 scale) "
                        "for a pixel to count as in contact (used only for "
                        "active_ratio and *_active columns).")

    # Metric parameters
    p.add_argument("--signal", type=str, default="shear", choices=["shear", "normal"],
                   help="Which per-frame signal drives SCR / quantile / TV: "
                        "'shear' = S_t (mean marker displacement, in px); "
                        "'normal' = P_t (normal-indentation proxy). "
                        "Default 'shear'.")
    p.add_argument("--force-low", type=float, default=0.0,
                   help="Lower bound of the in-band window for Stable Contact "
                        "Ratio, in the units of the chosen --signal "
                        "(pixels for shear, RGB-L2 sum for normal). Pick by "
                        "plotting with --save-plots.")
    p.add_argument("--force-high", type=float, default=float("inf"),
                   help="Upper bound of the in-band window for SCR. "
                        "Default infinity (no upper bound).")
    p.add_argument("--stable-min-frames", type=int, default=1,
                   help="Minimum length of an in-band run for the frames in "
                        "it to count toward SCR. Default 1 (no run-length "
                        "filter); set to e.g. 5 to require sustained in-band "
                        "contact across >= 5 consecutive frames.")
    p.add_argument("--area-thresh", type=float, default=0.005,
                   help="Normalized contact-mask area threshold (fraction of "
                        "non-marker pixels) for a frame to count as "
                        "'actively contacting'. Only affects active_ratio "
                        "and the *_active columns; does NOT affect SCR.")

    p.add_argument("--limit", type=int, default=None,
                   help="Optional limit on the number of runs processed (for testing).")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-frame progress output.")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    runs: List[Path] = list(args.run_dirs) if args.run_dirs else []
    if not runs and args.root is not None:
        runs.extend(discover_runs(args.root))
    runs = [r for r in runs if (r / "tactile_frames").is_dir()]
    runs = list(dict.fromkeys(runs))
    if args.limit is not None:
        runs = runs[: args.limit]

    if not runs:
        print("No runs found. Pass run directories or use --root.", file=sys.stderr)
        return 1

    print(f"Processing {len(runs)} run(s).")

    records: List[dict] = []
    for idx, run_dir in enumerate(runs, 1):
        tf = run_dir / "tactile_frames"
        labels = derive_labels(run_dir, args.root)
        n_frames = sum(1 for _ in list_frames(tf))
        if n_frames == 0:
            print(f"[{idx}/{len(runs)}] {run_dir} -- no frames, skipping.")
            continue

        print(f"[{idx}/{len(runs)}] {labels.get('model','?')}/"
              f"{labels.get('variant','') or '.'}/"
              f"{labels.get('run','?')}  ({n_frames} frames)")

        t0 = time.time()
        try:
            def progress(i, total):
                if args.quiet:
                    return
                if i == 1 or i == total or i % max(1, total // 20) == 0:
                    sys.stdout.write(f"\r    frame {i}/{total}")
                    sys.stdout.flush()
            traces = process_run(
                tf,
                downsample=args.downsample,
                ref_strategy=args.ref_strategy,
                ref_n=args.ref_n,
                ref_image_paths=args.ref_image,
                marker_thresh=args.marker_thresh,
                marker_dilate=args.marker_dilate,
                marker_min_area=args.marker_min_area,
                marker_max_area=args.marker_max_area,
                max_match_dist=args.max_match_dist,
                contact_tau=args.contact_tau,
                progress=progress,
            )
            if not args.quiet:
                sys.stdout.write("\n")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            print(f"    FAILED on {run_dir}; continuing.")
            continue

        metrics = compute_metrics_from_traces(
            traces,
            force_low=args.force_low,
            force_high=args.force_high,
            stable_min_frames=args.stable_min_frames,
            area_thresh=args.area_thresh,
            signal=args.signal,
        )
        dt = time.time() - t0
        print(f"    [{metrics.signal}] SCR={metrics.stable_contact_ratio:.3f}  "
              f"below={metrics.below_band_ratio:.3f}  "
              f"above={metrics.above_band_ratio:.3f}  "
              f"active={metrics.active_ratio:.3f}  "
              f"n_markers={traces.num_markers}/avg_tracked={metrics.mean_n_tracked:.1f}  "
              f"({dt:.1f}s)")
        print(f"    S (px): min={metrics.S_min:.3g}  q05={metrics.S_q05:.3g}  "
              f"q50={metrics.S_q50:.3g}  mean={metrics.S_mean:.3g}  "
              f"q95={metrics.S_q95:.3g}  q99={metrics.S_q99:.3g}  "
              f"max={metrics.S_max:.3g}  TV/f={metrics.TV_S_per_frame:.3g}")
        print(f"    S_act : min={metrics.S_min_active:.3g}  "
              f"q05={metrics.S_q05_active:.3g}  q50={metrics.S_q50_active:.3g}  "
              f"q95={metrics.S_q95_active:.3g}  q99={metrics.S_q99_active:.3g}  "
              f"max={metrics.S_max_active:.3g}  "
              f"S_max_marker(q99/max)={metrics.Smm_q99:.3g}/{metrics.Smm_max:.3g}")
        print(f"    P     : q50={metrics.P_q50:.3g}  q95={metrics.P_q95:.3g}  "
              f"q99={metrics.P_q99:.3g}  max={metrics.P_max:.3g}  "
              f"TV/f={metrics.TV_P_per_frame:.3g}  (diagnostic)")

        rec = {
            **labels,
            "run_dir": str(run_dir),
            **metrics.as_dict(),
        }
        records.append(rec)

        if args.save_traces is not None:
            outdir = args.save_traces
            outdir.mkdir(parents=True, exist_ok=True)
            tag = f"{labels.get('model','run')}_{labels.get('variant','')}_{labels.get('run','')}".strip("_")
            np.savez_compressed(
                outdir / f"{tag}.npz",
                frame_names=np.array(traces.frame_names),
                S=traces.S,
                S_max_marker=traces.S_max_marker,
                n_tracked=traces.n_tracked,
                P=traces.P,
                A=traces.A,
                max_local_D=traces.max_local_D,
                valid_pixels=traces.valid_pixels,
                num_markers=traces.num_markers,
                contact_tau=traces.contact_tau,
            )
        if args.save_plots is not None:
            tag = f"{labels.get('model','run')}_{labels.get('variant','')}_{labels.get('run','')}".strip("_")
            maybe_save_plot(traces, args.save_plots / f"{tag}.png", tag)

    if not records:
        print("No runs produced metrics.", file=sys.stderr)
        return 1

    fieldnames = list(records[0].keys())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec)
    print(f"Wrote {len(records)} rows to {args.out}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w") as f:
            json.dump(records, f, indent=2)
        print(f"Wrote JSON to {args.out_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
