# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
calibration.py — Beer-Lambert calibration engine, format-agnostic.

Consumed by s02_calibrate/calibrate.py. Works identically on RAW sets
(black-subtracted Bayer ADU; channels R, G1, G2, B) and sRGB sets
(IEC 61966-2-1 linearised; channels R, G, B). Derived channels GmB and
BdivG are computed for both.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import images, naming
from .fitting import auto_fit_mask, blank_lod, regression_stats


def process_set(
    set_dir: Path,
    roi_viewer: images.ROI | None,
    blank_prefixes: list[str] | tuple[str, ...] = naming.DEFAULT_BLANK_PREFIXES,
    exclude: list[str] | tuple[str, ...] = (),
    group_tol: float = naming.GROUP_TOL,
    clip_black: bool = True,
) -> list[dict]:
    """Process one acquisition set folder (RAW or sRGB, auto-detected).

    `exclude` drops named files (by filename, not full path) from the sample
    set before fitting — for images invalidated by a documented acquisition
    problem (e.g. a stale-blank timing gap) without discarding the whole set.

    Several blanks are averaged (mean of their ROI means) and the reference
    is that average. Each blank then also gets rows with role 'blank' and
    concentration NaN: its absorbance against the average, which is what
    a blank-based LOD needs. Files named dark_* are dark frames: their
    averaged ROI means are subtracted from every blank and sample mean.
    `group_tol` is the relative difference under which two concentrations
    of the set count as one; `clip_black=False` keeps RAW pixels below the
    black level in the mean (see images.read_raw_stats).

    Returns absorbance rows with keys: filename, set, role, concentration_um,
    channel, raw_mean, blank_mean, transmittance, absorbance, plus ROI descriptors.
    """
    files = images.list_images(set_dir)
    if not files:
        print(f"[calibration] WARNING: no image files in {set_dir}")
        return []

    if exclude:
        excluded = [f for f in files if f.name in exclude]
        for f in excluded:
            print(f"[calibration]   Excluding (--exclude-images): {f.name}")
        files = [f for f in files if f.name not in exclude]

    darks = [f for f in files if naming.is_dark(f.stem)]
    files = [f for f in files if f not in darks]
    blanks = [f for f in files if naming.is_blank(f.stem, blank_prefixes)]
    samples = [f for f in files if not naming.is_blank(f.stem, blank_prefixes)]

    if not blanks:
        print(f"[calibration] ERROR: no blank image in {set_dir}. Skipping set.")
        return []

    fmt = "RAW" if images.is_raw(blanks[0]) else "sRGB"
    print(
        f"[calibration] Set: {set_dir.name} ({fmt}) | "
        f"blank{'s' if len(blanks) > 1 else ''}: {', '.join(b.name for b in blanks)} | "
        f"{len(samples)} samples" + (f" | {len(darks)} dark frame(s)" if darks else "")
    )

    def read(f: Path) -> dict[str, dict[str, float]]:
        st = images.read_channel_stats(f, roi_viewer, clip_black=clip_black)
        _warn_clipping(f.name, st)
        return st

    dark = _average_means([read(f) for f in darks]) if darks else {}
    if dark:
        print(f"[calibration]   Dark means subtracted: { {k: f'{v:.4g}' for k, v in dark.items()} }")

    def means_of(st: dict[str, dict[str, float]]) -> dict[str, float]:
        return {ch: s["mean"] - dark.get(ch, 0.0) for ch, s in st.items()}

    blank_reads = [(b, read(b)) for b in blanks]
    blank_means = _average_means([means_of(st) for _, st in blank_reads])
    # Clipping of the reference: the worst blank of the set.
    blank_stats = {
        ch: {k: max(st[ch][k] for _, st in blank_reads) for k in ("frac_saturated", "frac_dark")}
        for ch in blank_means
    }
    print(f"[calibration]   Blank means: { {k: f'{v:.4g}' for k, v in blank_means.items()} }")
    if len(blanks) > 1:
        sds = {
            ch: float(np.std([means_of(st)[ch] for _, st in blank_reads], ddof=1))
            for ch in blank_means
        }
        print(
            f"[calibration]   SD across the {len(blanks)} blanks: "
            f"{ {k: f'{v:.4g}' for k, v in sds.items()} }"
        )

    rows: list[dict] = []
    if len(blanks) > 1:
        for b, st in blank_reads:
            rows += _image_rows(
                b.name, set_dir.name, "blank", float("nan"), means_of(st), st,
                blank_means, blank_stats,
            )  # fmt: skip

    known_concs: list[float] = []
    for f in sorted(samples):
        conc = naming.parse_concentration_um(f.stem, blank_prefixes)
        if conc is None:
            print(f"[calibration]   Skipping (no concentration): {f.name}")
            continue
        conc_grouped = naming.group_conc(conc, known_concs, group_tol)
        if conc_grouped not in known_concs:
            known_concs.append(conc_grouped)
        st = read(f)
        rows += _image_rows(
            f.name, set_dir.name, "sample", conc_grouped, means_of(st), st,
            blank_means, blank_stats,
        )  # fmt: skip
    return rows


def _average_means(reads: list[dict]) -> dict[str, float]:
    """Channel-wise mean of several {channel: mean or stats dict} readings."""
    out = {}
    for ch in reads[0]:
        vals = [r[ch]["mean"] if isinstance(r[ch], dict) else r[ch] for r in reads]
        out[ch] = float(np.mean(vals))
    return out


def _image_rows(
    name: str,
    set_name: str,
    role: str,
    conc: float,
    means: dict[str, float],
    stats: dict[str, dict[str, float]],
    blank_means: dict[str, float],
    blank_stats: dict[str, dict[str, float]],
) -> list[dict]:
    """Absorbance rows of one image: every sensor channel plus GmB and BdivG."""
    base = {"filename": name, "set": set_name, "role": role, "concentration_um": conc}
    rows: list[dict] = []
    for ch, mean_val in means.items():
        ref = blank_means.get(ch, 0.0)
        if ref <= 0:
            A = None
        else:
            T = mean_val / ref
            A = float(-np.log10(T)) if T > 0 else None
        s, sb = stats[ch], blank_stats.get(ch, {})
        rows.append(
            {
                **base,
                "channel": ch,
                "raw_mean": mean_val,
                "blank_mean": ref,
                "transmittance": mean_val / ref if ref > 0 else None,
                "absorbance": A,
                # ROI descriptors: robustness and clipping, sample then its blank
                "raw_sd": s["sd"],
                "raw_median": s["median"],
                "n_px": s["n_px"],
                "frac_saturated": s["frac_saturated"],
                "frac_dark": s["frac_dark"],
                "blank_frac_saturated": sb.get("frac_saturated"),
                "blank_frac_dark": sb.get("frac_dark"),
            }
        )

    # Derived channels (G = mean of all green channels)
    blank_g_vals = [v for k, v in blank_means.items() if k.startswith("G")]
    blank_g_avg = float(np.mean(blank_g_vals)) if blank_g_vals else None
    blank_b = blank_means.get("B")
    blank_gmb = (
        (blank_g_avg - blank_b) if (blank_g_avg is not None and blank_b is not None) else None
    )
    blank_bdivg = (blank_b / blank_g_avg) if (blank_g_avg and blank_b is not None) else None

    g_vals = [v for k, v in means.items() if k.startswith("G")]
    g_avg = float(np.mean(g_vals)) if g_vals else None
    b_val = means.get("B")

    if g_avg is not None and b_val is not None:
        # GmB: signal = G − B (positive; increases with [c] as B drops).
        # A_GmB = +log10((G−B)_sample / (G−B)_blank) — inverted transmittance.
        gmb = g_avg - b_val
        if blank_gmb and blank_gmb > 0 and gmb > 0:
            rows.append(
                {
                    **base,
                    "channel": "GmB",
                    "raw_mean": gmb,
                    "blank_mean": blank_gmb,
                    "transmittance": blank_gmb / gmb,
                    "absorbance": float(np.log10(gmb / blank_gmb)),
                }
            )

        # BdivG: T = (B/G)_sample / (B/G)_blank; A = −log10(T).
        if g_avg > 0 and blank_bdivg:
            bdivg = b_val / g_avg
            T_bdivg = bdivg / blank_bdivg
            rows.append(
                {
                    **base,
                    "channel": "BdivG",
                    "raw_mean": bdivg,
                    "blank_mean": blank_bdivg,
                    "transmittance": T_bdivg,
                    "absorbance": float(-np.log10(T_bdivg)) if T_bdivg > 0 else None,
                }
            )
    return rows


def _warn_clipping(name: str, stats: dict[str, dict[str, float]]) -> None:
    """Log every channel whose ROI has more clipped pixels than CLIP_WARN_FRACTION."""
    for ch, s in stats.items():
        for key, what in (("frac_saturated", "saturated"), ("frac_dark", "at the black level")):
            if s[key] > images.CLIP_WARN_FRACTION:
                print(
                    f"[calibration]   WARNING: {name} {ch}: {100 * s[key]:.2f}% of ROI pixels "
                    f"{what}; the mean is biased."
                )


def normalise_concentrations(
    rows: list[dict], tol: float = naming.GROUP_TOL
) -> list[tuple[float, float]]:
    """Merge concentrations across sets that fall within `tol` (in place).

    Returns every (original, merged-into) pair whose values differed, so the
    caller can report each merge. Blank rows (concentration NaN) are left alone.
    """
    all_concs_sorted = sorted(
        set(r["concentration_um"] for r in rows if not np.isnan(r["concentration_um"]))
    )
    canonical: list[float] = []
    conc_map: dict[float, float] = {}
    for c in all_concs_sorted:
        g = naming.group_conc(c, canonical, tol)
        if g not in canonical:
            canonical.append(g)
        conc_map[c] = g
    for r in rows:
        r["concentration_um"] = conc_map.get(r["concentration_um"], r["concentration_um"])
    return [(c, g) for c, g in conc_map.items() if c != g]


def build_calibration_table(df_img: pd.DataFrame) -> pd.DataFrame:
    """Mean ± SD absorbance per (concentration, channel) across sets.

    Images of one concentration within a set are technical replicates: they
    are averaged first, so each set counts once. absorbance_std is then the SD
    across sets (independent replicates), NaN when there is a single set.
    n_replicates counts sets; n_images counts every image behind the point.
    Blank rows are ignored.
    """
    valid = df_img.dropna(subset=["absorbance"])
    if "role" in valid:
        valid = valid[valid["role"] != "blank"]
    calib_rows = []
    for (conc, ch), grp in valid.groupby(["concentration_um", "channel"]):
        A_vals = grp.groupby("set")["absorbance"].mean().values
        n = len(A_vals)
        sd = float(np.std(A_vals, ddof=1)) if n > 1 else float("nan")
        calib_rows.append(
            {
                "concentration_um": conc,
                "channel": ch,
                "n_replicates": n,
                "n_images": len(grp),
                "absorbance_mean": float(np.mean(A_vals)),
                "absorbance_std": sd,
                "absorbance_sem": sd / np.sqrt(n),
            }
        )
    return pd.DataFrame(calib_rows)


def fit_channels(
    calib_df: pd.DataFrame,
    channels: list[str],
    max_fit_conc: float | None,
    force_zero: bool,
    df_img: pd.DataFrame | None = None,
) -> tuple[dict[str, dict], list[dict]]:
    """Per-channel linear fit of the Beer-Lambert regime.

    Returns (fit_results, residual_rows). fit_results carries full regression
    statistics (slope SE, 95% CI, s_yx, LOD, LOQ). With df_img holding blank
    rows (sets with several blanks) it adds the blank-based LOD/LOQ (see
    fitting.blank_lod); without them those columns are NaN. residual_rows hold one
    entry per calibration point per channel: predicted value, residual, and
    whether the point was inside the fitted linear regime.
    """
    fit_results: dict[str, dict] = {}
    residual_rows: list[dict] = []
    for ch in channels:
        ch_df = calib_df[calib_df["channel"] == ch].sort_values("concentration_um")
        x = ch_df["concentration_um"].values
        y = ch_df["absorbance_mean"].values

        mask = auto_fit_mask(x, y, max_fit_conc)
        if mask.sum() < 2:
            continue

        stats = regression_stats(x[mask], y[mask], force_zero)
        residuals_fit = stats.pop("residuals")

        blanks: dict[str, list[float]] = {}
        if df_img is not None and "role" in df_img:
            b = df_img[(df_img["role"] == "blank") & (df_img["channel"] == ch)]
            blanks = {k: g["absorbance"].astype(float).tolist() for k, g in b.groupby("set")}
        fit_results[ch] = {
            **stats,
            **blank_lod(blanks, stats["slope"]),
            "min_fit_conc": float(x[mask].min()),
            "max_fit_conc": float(x[mask].max()),
            "n_fit_points": int(mask.sum()),
        }

        y_pred_all = stats["slope"] * x + stats["intercept"]
        fit_idx = 0
        for i in range(len(x)):
            in_fit = bool(mask[i])
            residual_rows.append(
                {
                    "channel": ch,
                    "concentration_um": float(x[i]),
                    "absorbance_mean": float(y[i]),
                    "predicted": float(y_pred_all[i]),
                    "residual": float(residuals_fit[fit_idx])
                    if in_fit
                    else float(y[i] - y_pred_all[i]),
                    "in_fit": in_fit,
                }
            )
            if in_fit:
                fit_idx += 1

        print(
            f"[calibration] Fit {ch}: slope={stats['slope']:.5g} ± "
            f"{stats['slope_ci95']:.2g} µM⁻¹ (95% CI)  "
            f"R²={stats['r2']:.4f}  LOD={stats['lod']:.3g} µM  LOQ={stats['loq']:.3g} µM  "
            f"fit range: [{x[mask].min():.1f}, {x[mask].max():.1f}] µM"
        )
    return fit_results, residual_rows


def write_summary(
    calib_df: pd.DataFrame,
    fit_results: dict,
    channels: list[str],
    n_sets: int,
    roi: images.ROI | None,
    out_path: Path,
    force_zero: bool,
    image_format: str = "RAW",
    spectral_info: dict | None = None,
    analyte_peak_nm: float | None = None,
    fit_rule: str | None = None,
    extra_notes: list[str] | None = None,
) -> None:
    """Markdown summary table, paper-ready."""
    fmt_note = (
        "RAW (linear Bayer ADU, black-subtracted)"
        if image_format == "RAW"
        else f"{image_format} (IEC 61966-2-1 sRGB transfer function inverted before channel "
        "means; any camera tone curve is NOT undone)"
    )
    lines = [
        "# Lambert-Beer calibration summary",
        "",
        "*Generated by raw-image-analysis s02_calibrate.*",
        "",
        "## Acquisition",
        f"- Image data: {fmt_note}",
        f"- Number of acquisition sets (replicates): {n_sets}",
        f"- ROI: {roi if roi else 'whole image'} (viewer coordinates, x y w h)",
        "- Absorbance model: A = ε·l·c "
        f"{'(forced through origin)' if force_zero else '(free intercept)'}",
        "",
        "## Fit results per channel",
        "",
        "| Channel | Slope ± 95% CI (ε·l, µM⁻¹) | Intercept | "
        f"{'R² (uncentred)' if force_zero else 'R²'} | "
        "LOD (µM) | LOQ (µM) | Max fit [c] (µM) |",
        "|---------|---------------------------|-----------|----|----------|"
        "----------|------------------|",
    ]
    has_blank_lod = any(np.isfinite(fit_results.get(ch, {}).get("lod_blank", np.nan)) for ch in channels)
    for ch in channels:
        fr = fit_results.get(ch, {})
        slope = fr.get("slope", float("nan"))
        ci = fr.get("slope_ci95", float("nan"))
        intercept = fr.get("intercept", 0.0) if not force_zero else 0.0
        r2 = fr.get("r2", float("nan"))
        lod = fr.get("lod", float("nan"))
        loq = fr.get("loq", float("nan"))
        max_c = fr.get("max_fit_conc", float("nan"))
        lines.append(
            f"| {ch} | {slope:.5g} ± {ci:.2g} | {intercept:.4g} | {r2:.4f} "
            f"| {lod:.3g} | {loq:.3g} | {max_c:.1f} |"
        )

    lines += [
        "",
        "LOD = 3.3·s_y/x / |slope|, LOQ = 10·s_y/x / |slope| (ICH Q2, σ = residual SD "
        "of the regression on the mean absorbances; optimistic when few points are "
        "fitted). Slope CI is t-based on the fitted points.",
    ]
    if force_zero:
        lines += ["", "Through the origin R² is uncentred, 1 − SS_res/Σy²."]
    if has_blank_lod:
        lines += [
            "",
            "Blank-based limits (ICH Q2, σ = SD of blank replicates, pooled within sets):",
            "",
            "| Channel | s_blank (A) | dof | LOD (µM) | LOQ (µM) |",
            "|---------|-------------|-----|----------|----------|",
        ]
        for ch in channels:
            fr = fit_results.get(ch, {})
            if np.isfinite(fr.get("lod_blank", np.nan)):
                lines.append(
                    f"| {ch} | {fr['s_blank']:.3g} | {fr['blank_dof']} "
                    f"| {fr['lod_blank']:.3g} | {fr['loq_blank']:.3g} |"
                )
    if fit_rule:
        lines += ["", f"Linear range: {fit_rule}"]
    for note in extra_notes or []:
        lines += ["", note]

    lines += [
        "",
        "## Calibration table (mean ± SD absorbance across sets)",
        "",
        "Images of one concentration within a set are averaged first; the SD is "
        "across sets, and is left blank (—) with a single set.",
        "",
    ]

    header = (
        "| [c] (µM) |"
        + " | ".join(f"A_{ch} (mean ± SD)" for ch in channels if ch in calib_df["channel"].values)
        + " |"
    )
    lines.append(header)
    lines.append("|" + "---|" * (len(header.split("|")) - 1))

    for conc in sorted(calib_df["concentration_um"].unique()):
        row_parts = [f"{conc:.3g}"]
        for ch in channels:
            sub = calib_df[(calib_df["concentration_um"] == conc) & (calib_df["channel"] == ch)]
            if sub.empty:
                row_parts.append("—")
            else:
                m = sub["absorbance_mean"].values[0]
                s = sub["absorbance_std"].values[0]
                row_parts.append(f"{m:.4f} ± {s:.4f}" if np.isfinite(s) else f"{m:.4f} ± —")
        lines.append("| " + " | ".join(row_parts) + " |")

    if spectral_info and not spectral_info.get("error"):
        device_key = spectral_info.get("device_key", "average_all")
        fallback = spectral_info.get("fallback_to_average", True)
        make = spectral_info.get("make", "")
        model = spectral_info.get("model", "")
        peak_nm = spectral_info.get("peak_wavelengths_nm", {})
        eff_nm = spectral_info.get("effective_wavelengths_nm", {})
        citation = spectral_info.get("citation", "")

        lines += [
            "",
            "## Camera spectral sensitivity",
            "",
            f"Camera: {make} {model}".strip(),
            f"Ohlab profile: `{device_key}`"
            + (" *(fallback — exact model not in database)*" if fallback else ""),
            "",
            "| Channel | Peak λ (nm) | Effective λ (nm) |",
            "|---------|------------|-----------------|",
        ]
        for ch in ["R", "G", "B"]:
            lines.append(f"| {ch} | {peak_nm.get(ch, '—')} | {eff_nm.get(ch, '—')} |")

        if analyte_peak_nm is not None:
            try:
                from core.spectral import WAVELENGTHS, load_sensitivity

                S = load_sensitivity(device_key)
                sens = {
                    ch: float(np.interp(analyte_peak_nm, WAVELENGTHS, S[:, i]))
                    for i, ch in enumerate(["R", "G", "B"])
                }
                best_ch = max(sens, key=sens.get)
                lines += [
                    "",
                    f"**Analyte absorption peak:** {analyte_peak_nm:.0f} nm",
                    "",
                    "| Channel | Sensitivity at analyte peak |",
                    "|---------|----------------------------|",
                ]
                for ch in ["R", "G", "B"]:
                    marker = " ← **recommended**" if ch == best_ch else ""
                    lines.append(f"| {ch} | {sens[ch]:.4f}{marker} |")
                lines += [
                    "",
                    f"Highest camera sensitivity at {analyte_peak_nm:.0f} nm: "
                    f"**{best_ch} channel**.",
                ]
            except Exception as exc:
                lines.append(f"*(Channel prediction failed: {exc})*")

        if citation:
            lines += ["", f"*Sensitivity data: {citation}*"]

    lines += ["", "*End of summary.*"]
    out_path.write_text("\n".join(lines), encoding="utf-8")
