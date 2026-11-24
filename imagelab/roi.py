# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
roi.py — automatic ROI selection by spatial homogeneity.

Finds the most homogeneous rectangle in an acquisition set from two maps:

  1. Blank CV map  : per-block coefficient of variation in the blank image
                     (hotspots, reflections, vignetting edges)
  2. Signal CV map : per-block CV of blank-corrected signal across all
                     samples (regions where the measurement is unstable)

Their normalised sum is minimised over a sliding window. The functions below
are copied from doctor-mirabilis/raw-image-analysis/scripts/roi_selector.py
(see imagelab.core.VENDORED_FROM); select_roi() is that script's main()
without the file output, so the app and the CLI choose the same ROI for the
same inputs. One difference: blocks with no signal (infinite or undefined CV)
are kept out of the search instead of breaking it, and a search that finds no
clean window raises an error.

Assumption: the sample fills the frame. The score rewards uniformity, and a
background without analyte is uniform too; in a wider shot it can win.

Inputs:  blank path, sample paths, channel, block size, window size.
Outputs: RoiResult with the ROI in viewer coordinates and the three maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .core import images


def load_channel_plane_raw(path: Path, channel: str) -> tuple[np.ndarray, dict]:
    """Sub-sampled sensor plane for one Bayer channel, black-subtracted.

    Returns (plane, info) where info carries flip/bayer_shape for coordinate
    conversion. Plane pixel pitch = 2 sensor px (Bayer subsampling).
    """
    import rawpy

    with rawpy.imread(str(path)) as raw:
        bayer = raw.raw_image_visible.copy().astype(np.float64)
        colors = raw.raw_colors_visible
        flip = int(raw.sizes.flip)
        black_levels = [int(v) for v in raw.black_level_per_channel]
        color_desc = raw.color_desc.decode("ascii") if raw.color_desc else "RGGB"

    ch_names = images.bayer_channel_names(color_desc)
    targets = [i for i, n in ch_names.items() if n == channel or n.rstrip("12") == channel]
    if not targets:
        raise ValueError(f"channel {channel!r} not in Bayer pattern {color_desc}")
    ch_idx = targets[0]

    # Locate the channel inside the 2×2 Bayer tile and subsample
    tile = colors[:2, :2]
    pos = np.argwhere(tile == ch_idx)
    if len(pos) == 0:
        raise ValueError(f"channel index {ch_idx} not found in Bayer tile")
    r0, c0 = pos[0]
    plane = bayer[r0::2, c0::2] - black_levels[ch_idx]

    info = {"flip": flip, "bayer_shape": bayer.shape, "pitch": 2, "offset": (int(c0), int(r0))}
    return plane, info


def load_channel_plane_srgb(path: Path, channel: str) -> tuple[np.ndarray, dict]:
    """Linearised channel plane from an 8- or 16-bit sRGB image. Pitch = 1 px."""
    arr, _, _ = images.read_srgb_linear(path)
    idx = {"R": 0, "G": 1, "B": 2}.get(channel.rstrip("12"))
    if idx is None:
        raise ValueError(f"channel {channel!r} not valid for sRGB (use R, G or B)")
    info = {"flip": 0, "bayer_shape": arr.shape[:2], "pitch": 1, "offset": (0, 0)}
    return arr[:, :, idx].astype(np.float64), info


def load_channel_plane(path: Path, channel: str) -> tuple[np.ndarray, dict]:
    """Load one channel plane (+ geometry info), dispatching on RAW vs sRGB format."""
    if images.is_raw(path):
        return load_channel_plane_raw(path, channel)
    return load_channel_plane_srgb(path, channel)


# ─── Grid statistics ──────────────────────────────────────────────────────────


def block_stats(arr: np.ndarray, block: int) -> tuple[np.ndarray, np.ndarray]:
    """Mean and CV (%) for non-overlapping blocks."""
    H, W = arr.shape
    gH, gW = H // block, W // block
    mean_grid = np.zeros((gH, gW))
    cv_grid = np.zeros((gH, gW))
    for gi in range(gH):
        for gj in range(gW):
            cell = arr[gi * block : (gi + 1) * block, gj * block : (gj + 1) * block]
            m = cell.mean()
            mean_grid[gi, gj] = m
            cv_grid[gi, gj] = cell.std() / m * 100 if m > 0 else np.inf
    return mean_grid, cv_grid


def best_window(score_map: np.ndarray, win_h: int, win_w: int) -> tuple[tuple[int, int], float]:
    """Window position minimising mean score (summed-area table).

    If win_h == score_map.shape[0] (or win_w == shape[1]), there is no slack
    to slide in that axis and the window is forced to span the full grid
    there regardless of score — see best_window_optimal_aspect() below."""
    gH, gW = score_map.shape
    cum = np.cumsum(np.cumsum(score_map, 0), 1)

    def box_mean(r1, c1, r2, c2):
        s = cum[r2, c2]
        if r1 > 0:
            s -= cum[r1 - 1, c2]
        if c1 > 0:
            s -= cum[r2, c1 - 1]
        if r1 > 0 and c1 > 0:
            s += cum[r1 - 1, c1 - 1]
        return s / ((r2 - r1 + 1) * (c2 - c1 + 1))

    best_val = np.inf
    best_pos = (0, 0)
    for r in range(gH - win_h + 1):
        for c in range(gW - win_w + 1):
            val = box_mean(r, c, r + win_h - 1, c + win_w - 1)
            if val < best_val:
                best_val, best_pos = val, (r, c)
    return best_pos, best_val


def best_window_optimal_aspect(
    score_map: np.ndarray, area: int
) -> tuple[tuple[int, int], tuple[int, int], float]:
    """Try every (win_h, win_w) exact-divisor pair of `area` that fits inside
    score_map, run best_window() for each, and return the shape/position/value
    of whichever has the lowest mean score.

    Same total block count (same pixel count, no shot-noise tradeoff) at
    whichever aspect ratio actually clears the CV hotspots for this scene —
    see the module docstring. Falls back to (1, area) / (area, 1) if area has
    no divisor pair that fits the grid.
    """
    gH, gW = score_map.shape
    best_shape = None
    best_pos = (0, 0)
    best_val = np.inf
    for win_h in range(1, gH + 1):
        if area % win_h != 0:
            continue
        win_w = area // win_h
        if win_w < 1 or win_w > gW:
            continue
        pos, val = best_window(score_map, win_h, win_w)
        if val < best_val:
            best_val, best_pos, best_shape = val, pos, (win_h, win_w)
    if best_shape is None:
        raise ValueError(
            f"area={area} has no (win_h, win_w) divisor pair fitting a "
            f"{gH}x{gW} grid; pick an area with more divisors or shrink it"
        )
    return best_shape, best_pos, best_val


# ─── Whole selection (roi_selector.main without file output) ─────────────────

_NO_SIGNAL_PENALTY = 1e6


def _normalised(grid: np.ndarray) -> np.ndarray:
    """grid / its largest finite value; non-finite cells stay non-finite.

    Identical to grid / grid.max() whenever every cell is finite, which keeps
    the selection equal to the reference script on clean data.
    """
    finite = np.isfinite(grid)
    top = grid[finite].max() if finite.any() else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(finite, grid / top if top > 0 else 0.0, np.inf)


@dataclass
class RoiResult:
    """Recommended ROI (viewer coords x, y, w, h) plus the maps it came from."""

    roi: tuple[int, int, int, int]
    score: float
    block_px: int
    window_blocks: tuple[int, int]  # (win_h, win_w)
    blank_cv: np.ndarray
    signal_cv: np.ndarray
    combined: np.ndarray
    extent: list[int]  # imshow extent in native (sensor or image) px
    roi_native: tuple[int, int, int, int]
    flip: int = 0  # libraw orientation of the reference image
    bayer_shape: tuple[int, int] = (0, 0)

    def viewer_maps(self) -> tuple[dict[str, np.ndarray], list[float]]:
        """The three maps rotated to display orientation, with their imshow extent."""
        # flip 6 = sensor rotated 90° CW for display, 5 = 90° CCW, 3 = 180°
        k = {6: -1, 5: 1, 3: 2}.get(self.flip, 0)
        maps = {
            "blank_cv": np.rot90(self.blank_cv, k),
            "signal_cv": np.rot90(self.signal_cv, k),
            "combined": np.rot90(self.combined, k),
        }
        gh, gw = self.combined.shape
        covered = (0, 0, gw * self.block_px, gh * self.block_px)  # sensor px the grid spans
        vx, vy, vw, vh = images.bayer_roi_to_viewer(covered, self.flip, self.bayer_shape)
        return maps, [vx, vx + vw, vy + vh, vy]


def select_roi(
    blank_path: Path,
    sample_paths: list[Path],
    channel: str = "B",
    block_px: int = 100,
    win_h: int = 4,
    win_w: int = 8,
    search_aspect: bool = False,
) -> RoiResult:
    """Most homogeneous window over blank CV + blank-corrected signal CV."""
    if not sample_paths:
        raise ValueError("ROI selection needs at least one sample image besides the blank.")
    plane_blank, info = load_channel_plane(blank_path, channel)
    pitch = info["pitch"]
    block = max(1, block_px // pitch)  # plane units
    H, W = plane_blank.shape
    gH, gW = H // block, W // block

    blank_mean_grid, blank_cv_grid = block_stats(plane_blank, block)

    sample_block_means = np.zeros((len(sample_paths), gH, gW))
    for i, f in enumerate(sample_paths):
        plane, _ = load_channel_plane(f, channel)
        for gi in range(gH):
            for gj in range(gW):
                s = plane[gi * block : (gi + 1) * block, gj * block : (gj + 1) * block].mean()
                sample_block_means[i, gi, gj] = s / max(blank_mean_grid[gi, gj], 1e-9)
    signal_cv_grid = sample_block_means.std(axis=0) / (sample_block_means.mean(axis=0) + 1e-9) * 100

    combined = _normalised(blank_cv_grid) + _normalised(signal_cv_grid)
    # Blocks with no usable signal (mean <= 0: black frame edges, dead regions) have an
    # infinite or undefined CV. A large finite penalty keeps the summed-area table
    # valid and puts any window that touches them out of contention.
    bad = ~np.isfinite(combined)
    score = np.where(bad, _NO_SIGNAL_PENALTY, combined)
    if search_aspect:
        (win_h, win_w), (r0, c0), best_val = best_window_optimal_aspect(score, win_h * win_w)
    else:
        if win_h > gH or win_w > gW:
            raise ValueError(
                f"Window {win_h}x{win_w} blocks does not fit the {gH}x{gW} block grid; "
                "use a smaller window or block."
            )
        (r0, c0), best_val = best_window(score, win_h, win_w)
    if not best_val <= 2.0:  # each normalised map is <= 1, so a clean window scores <= 2
        raise ValueError(
            f"Every {win_h}x{win_w}-block window overlaps blocks with no signal "
            f"({int(bad.sum())} of {bad.size}): dark or black regions in the images. "
            "Use a smaller window, or draw the ROI by hand."
        )

    roi_native = (
        c0 * block * pitch,
        r0 * block * pitch,
        win_w * block * pitch,
        win_h * block * pitch,
    )
    roi_viewer = images.bayer_roi_to_viewer(roi_native, info["flip"], info["bayer_shape"])
    return RoiResult(
        roi=tuple(int(v) for v in roi_viewer),
        score=float(best_val),
        block_px=block * pitch,
        window_blocks=(win_h, win_w),
        # NaN (drawn blank) rather than inf, so the colour scale of the maps stays usable
        blank_cv=np.where(np.isfinite(blank_cv_grid), blank_cv_grid, np.nan),
        signal_cv=np.where(np.isfinite(signal_cv_grid), signal_cv_grid, np.nan),
        combined=np.where(bad, np.nan, combined),
        extent=[0, W * pitch, H * pitch, 0],
        roi_native=tuple(int(v) for v in roi_native),
        flip=int(info["flip"]),
        bayer_shape=tuple(int(v) for v in info["bayer_shape"]),
    )
