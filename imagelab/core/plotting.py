# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
plotting.py — Beer-Lambert calibration plots, shared by RAW and sRGB paths.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CHANNEL_COLORS = {
    "R": "#e74c3c",
    "G": "#27ae60",
    "G1": "#2ecc71",
    "G2": "#1abc9c",
    "B": "#2980b9",
    # image-lab: derived channels in BCMaterials tones (orange is kept for the ROI).
    "GmB": "#747373",  # G − B differential (cool grey 11)
    "BdivG": "#0D52A0",  # B/G ratio (BCMaterials dark blue, a shade of B)
    "L": "#C4C4C4",
}

CHANNEL_ORDER = ["R", "G1", "G2", "G", "B", "GmB", "BdivG", "L"]


def order_channels(channels: list[str]) -> list[str]:
    """Sort channels into canonical display order; unknown channels go last."""
    return sorted(channels, key=lambda c: CHANNEL_ORDER.index(c) if c in CHANNEL_ORDER else 99)


def _fmt_r2(r2: float) -> str:
    return f"R² = {r2:.4f}"


def _fmt_slope(slope: float, unit: str = "µM") -> str:
    if abs(slope) < 1e-4:
        return f"ε·l = {slope * 1e6:.3g} ×10⁻⁶ {unit}⁻¹"
    return f"ε·l = {slope:.5g} {unit}⁻¹"


def plot_panels(
    calib_df: pd.DataFrame,
    channels: list[str],
    fit_results: dict,
    out_path: Path,
    highlight: str | None = None,
    force_zero: bool = False,
    title: str = "Lambert-Beer calibration",
    unit: str = "µM",
) -> None:
    """One subplot per channel, data + linear fit."""
    n = len(channels)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows), squeeze=False)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)

    for idx, ch in enumerate(channels):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        ch_df = calib_df[calib_df["channel"] == ch].sort_values("concentration_um")
        if ch_df.empty:
            ax.set_visible(False)
            continue

        x = ch_df["concentration_um"].values
        y = ch_df["absorbance_mean"].values
        yerr = ch_df["absorbance_std"].values

        color = CHANNEL_COLORS.get(ch, "#7f8c8d")
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o",
            color=color,
            markerfacecolor=color,
            ecolor=color,
            capsize=4,
            capthick=1.2,
            linewidth=1.2,
            markersize=6,
            label="data",
            zorder=3,
        )

        fr = fit_results.get(ch, {})
        slope = fr.get("slope", 0)
        intercept = fr.get("intercept", 0)
        r2 = fr.get("r2", 0)
        max_fit = fr.get("max_fit_conc", x.max())

        x_fit = np.linspace(0, max_fit, 200)
        y_fit = slope * x_fit + (0 if force_zero else intercept)
        ax.plot(
            x_fit,
            y_fit,
            color=color,
            linewidth=1.8,
            linestyle="--",
            alpha=0.85,
            label="fit",
            zorder=2,
        )

        ax.text(
            0.97,
            0.05,
            f"{_fmt_r2(r2)}\n{_fmt_slope(slope, unit)}",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.85),
        )

        ax.set_xlabel(f"Concentration ({unit})", fontsize=9)
        ax.set_ylabel("Absorbance (A.U.)", fontsize=9)
        ax.set_title(
            f"Channel {ch}",
            fontsize=10,
            fontweight="bold" if ch == highlight else "normal",
            color=color,
        )
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(
    residuals_df: pd.DataFrame,
    channels: list[str],
    out_path: Path,
    unit: str = "µM",
) -> None:
    """Residuals vs concentration, one panel per channel. Filled markers =
    points inside the fitted linear regime; open = excluded. Curvature here
    justifies (or indicts) the chosen fit range."""
    n = len(channels)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.2 * nrows), squeeze=False)
    fig.suptitle("Fit residuals (A − A_pred)", fontsize=12, fontweight="bold", y=1.02)

    for idx, ch in enumerate(channels):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]
        ch_df = residuals_df[residuals_df["channel"] == ch].sort_values("concentration_um")
        if ch_df.empty:
            ax.set_visible(False)
            continue
        color = CHANNEL_COLORS.get(ch, "#7f8c8d")
        infit = ch_df[ch_df["in_fit"]]
        outfit = ch_df[~ch_df["in_fit"]]
        ax.axhline(0, color="#555555", linewidth=0.8)
        ax.plot(
            infit["concentration_um"],
            infit["residual"],
            "o",
            color=color,
            markersize=6,
            label="fitted",
        )
        if not outfit.empty:
            ax.plot(
                outfit["concentration_um"],
                outfit["residual"],
                "o",
                markerfacecolor="none",
                markeredgecolor=color,
                markersize=6,
                label="excluded",
            )
        ax.set_xlabel(f"Concentration ({unit})", fontsize=9)
        ax.set_ylabel("Residual (A.U.)", fontsize=9)
        ax.set_title(f"Channel {ch}", fontsize=10, color=color)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, framealpha=0.8)

    for idx in range(n, nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r][c].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_log_overlay(
    calib_df: pd.DataFrame,
    channels: list[str],
    out_path: Path,
    highlight: str | None = None,
    title: str = "Lambert-Beer — full concentration range (log x)",
    unit: str = "µM",
) -> None:
    """Log-x overlay to reveal dynamic range."""
    fig, ax = plt.subplots(figsize=(6.5, 5))

    for ch in channels:
        ch_df = calib_df[calib_df["channel"] == ch].sort_values("concentration_um")
        if ch_df.empty:
            continue
        x = ch_df["concentration_um"].values
        y = ch_df["absorbance_mean"].values
        yerr = ch_df["absorbance_std"].values
        color = CHANNEL_COLORS.get(ch, "#7f8c8d")
        lw = 2.0 if ch == highlight else 1.2
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o-",
            color=color,
            ecolor=color,
            capsize=3,
            capthick=1.0,
            linewidth=lw,
            markersize=5,
            label=f"Ch {ch}",
        )

    ax.set_xscale("log")
    ax.set_xlabel(f"Concentration ({unit}, log scale)", fontsize=10)
    ax.set_ylabel("Absorbance (A.U.)", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_linear_overlay(
    calib_df: pd.DataFrame,
    channels: list[str],
    fit_results: dict,
    out_path: Path,
    highlight: str | None = None,
    force_zero: bool = False,
    title: str = "Lambert-Beer calibration — linear scale",
    unit: str = "µM",
) -> None:
    """All channels on one linear-scale panel."""
    fig, ax = plt.subplots(figsize=(7, 5))

    for ch in channels:
        ch_df = calib_df[calib_df["channel"] == ch].sort_values("concentration_um")
        if ch_df.empty:
            continue
        x = ch_df["concentration_um"].values
        y = ch_df["absorbance_mean"].values
        yerr = ch_df["absorbance_std"].values
        color = CHANNEL_COLORS.get(ch, "#7f8c8d")
        lw = 2.2 if ch == highlight else 1.2
        ax.errorbar(
            x,
            y,
            yerr=yerr,
            fmt="o-",
            color=color,
            ecolor=color,
            capsize=3,
            capthick=1.0,
            linewidth=lw,
            markersize=5,
            label=f"Ch {ch}",
            zorder=3 if ch == highlight else 2,
        )

        fr = fit_results.get(ch, {})
        slope = fr.get("slope", 0)
        intercept = fr.get("intercept", 0)
        max_fit = fr.get("max_fit_conc", x.max())

        x_fit = np.linspace(0, max_fit, 300)
        y_fit = slope * x_fit + (0 if force_zero else intercept)
        ax.plot(x_fit, y_fit, color=color, linewidth=1.5, linestyle="--", alpha=0.8, zorder=1)

        if ch == highlight:
            ax.text(
                0.97,
                0.05,
                f"Ch {ch}  {_fmt_r2(fr.get('r2', 0))}\n{_fmt_slope(slope, unit)}",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, alpha=0.85),
            )

    ax.set_xlabel(f"Concentration ({unit})", fontsize=10)
    ax.set_ylabel("Absorbance (A.U.)", fontsize=10)
    ax.set_title(title, fontsize=11)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9, framealpha=0.8)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
