# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
forward.py — Beer-Lambert-Bayer forward model.

Numerically integrates, for each camera channel,

    I_ch(c) = ∫ φ(λ) T_ch(λ) 10^(−ε(λ) c l) dλ
    A_ch(c) = −log10[ I_ch(c) / I_ch(0) ]

from an illuminant spectrum φ(λ), the camera spectral sensitivities T_ch(λ)
and the analyte molar absorptivity ε(λ) obtained from UV-Vis spectra. The
effective optical path l_cam is fitted so the predicted slope matches the
measured calibration.

Computation functions copied verbatim from doctor-mirabilis/raw-image-
analysis/scripts/forward_model.py (see imagelab.core.VENDORED_FROM); the
loaders take paths or file-like objects so uploads work unchanged.

Inputs:  illuminant CSV, UV-Vis CSV(s), a sensitivity set (built-in or CSV).
Outputs: predicted absorbance per channel on any concentration grid.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

# Integration grid: 400–700 nm at 1 nm steps
_GRID = np.arange(400.0, 701.0, 1.0)  # 301 points

_RATIO_PAIRS = {
    "BdivG": ("B", "G"),
    "RdivG": ("R", "G"),
    "RdivB": ("R", "B"),
    "GdivB": ("G", "B"),
}

LN10 = np.log(10.0)


def _read_csv_numeric(path: Path) -> pd.DataFrame:
    """
    Read a UV-Vis or spectrometer CSV robustly.
    Pandas 3 defaults to an Arrow string backend; this forces all columns to
    numeric, dropping non-parseable footer/header rows automatically.
    """
    df = pd.read_csv(path, header=0)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[df.columns[0]]).reset_index(drop=True)
    return df


# ─── Data loaders ─────────────────────────────────────────────────────────────


def load_illuminant(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    Load illuminant CSV.  Two formats are supported:
    - USB spectrometer (≥3 cols): wavelength, dark, LED light → φ = LED − dark, clipped ≥ 0
    - Standard illuminant (2 cols): wavelength, S(λ) → φ = S(λ) directly
    Returns (lam, phi) sorted ascending.
    """
    df = _read_csv_numeric(path)
    lam = df.iloc[:, 0].to_numpy(dtype=float)
    if len(df.columns) >= 3:
        dark = df.iloc[:, 1].to_numpy(dtype=float)
        led = df.iloc[:, 2].to_numpy(dtype=float)
        phi = np.clip(led - dark, 0.0, None)
    else:
        phi = df.iloc[:, 1].to_numpy(dtype=float)
    order = np.argsort(lam)
    return lam[order], phi[order]


def _col_to_um(col: str) -> float | None:
    """
    Parse a UV-Vis column header to µM.  None if not a concentration label.
    Handles optional prefix (e.g. 'MB_7.812uM', 'FC_125µM').
    """
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*([µuU]M|mM|M)\s*$", str(col).strip())
    if not m:
        return None
    val = float(m.group(1).replace(",", "."))
    unit = m.group(2).replace("µ", "u").lower()
    if unit == "mm":
        return val * 1000.0
    if unit == "m":
        return val * 1e6
    return val


def load_uvvis(
    paths: list[Path],
    pathlength_cm: float,
    max_fit_conc_um: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load one or more UV-Vis replicates and compute ε(λ).

    Returns
    -------
    lam      : wavelength array (nm), ascending
    eps_mean : ε(λ) in M⁻¹ cm⁻¹, mean over replicates, clipped ≥ 0
    eps_std  : inter-replicate std (zero if single replicate)
    """
    all_eps: list[np.ndarray] = []
    ref_lam: np.ndarray | None = None

    for path in paths:
        df = _read_csv_numeric(path)
        lam = df.iloc[:, 0].to_numpy(dtype=float)

        if lam[0] > lam[-1]:
            df = df.iloc[::-1].reset_index(drop=True)
            lam = df.iloc[:, 0].to_numpy(dtype=float)

        concs_um: list[float] = []
        a_cols: list[np.ndarray] = []

        # Detect format: if col 0 header is itself a concentration label, the CSV uses
        # interleaved pairs — (wavelength_col, absorbance_col) per concentration.
        # Otherwise standard format: col 0 = wavelength, optional blank, then concentrations.
        if _col_to_um(df.columns[0]) is not None:
            # Interleaved format: even cols = wavelength (labeled with conc), odd = absorbance
            blank = np.zeros(len(df))
            for i in range(0, len(df.columns) - 1, 2):
                c = _col_to_um(df.columns[i])
                if c is not None:
                    concs_um.append(c)
                    a_cols.append(df.iloc[:, i + 1].to_numpy(dtype=float))
        else:
            # Standard format: col 0 = wavelength, col 1 = blank (if no conc label) or conc
            has_blank = _col_to_um(df.columns[1]) is None
            blank = df.iloc[:, 1].to_numpy(dtype=float) if has_blank else np.zeros(len(df))
            col_start = 2 if has_blank else 1
            for i in range(col_start, len(df.columns)):
                c = _col_to_um(df.columns[i])
                if c is not None:
                    concs_um.append(c)
                    a_cols.append(df.iloc[:, i].to_numpy(dtype=float))

        if not concs_um:
            raise ValueError(f"No concentration columns found in {path.name}")

        concs_M = np.array(concs_um) * 1e-6
        A_net = np.column_stack(a_cols) - blank[:, None]

        keep = concs_M <= max_fit_conc_um * 1e-6
        c_fit = concs_M[keep]
        A_fit = A_net[:, keep]

        sum_c2 = float(np.dot(c_fit, c_fit))
        eps_l = (A_fit @ c_fit) / sum_c2
        eps = np.clip(eps_l / pathlength_cm, 0.0, None)  # M⁻¹ cm⁻¹

        if ref_lam is None:
            ref_lam = lam
        all_eps.append(np.interp(ref_lam, lam, eps, left=0.0, right=0.0))

    if len(all_eps) == 1:
        return ref_lam, all_eps[0], np.zeros_like(all_eps[0])

    stack = np.column_stack(all_eps)
    return ref_lam, stack.mean(axis=1), stack.std(axis=1, ddof=1)


# ─── Grid helpers ─────────────────────────────────────────────────────────────


def _to_grid(lam: np.ndarray, vals: np.ndarray) -> np.ndarray:
    return np.interp(_GRID, lam, vals, left=0.0, right=0.0)


def _sens_to_grid(wl: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Interpolate 31×3 Ohlab sensitivity onto _GRID. Returns (n_grid, 3)."""
    out = np.zeros((len(_GRID), 3))
    for i in range(3):
        out[:, i] = np.interp(_GRID, wl, S[:, i], left=0.0, right=0.0)
    return out


# ─── Forward model ────────────────────────────────────────────────────────────


def predict_absorbance(
    c_arr: np.ndarray,  # concentrations in M
    phi_g: np.ndarray,  # φ(λ) on _GRID
    T_g: np.ndarray,  # T_ch(λ) on _GRID, shape (n_grid, 3): R G B
    eps_g: np.ndarray,  # ε(λ) in M⁻¹ cm⁻¹ on _GRID
    l_cam: float,  # path length in cm
) -> dict[str, np.ndarray]:
    """
    Compute A_ch(c) = −log10[I_ch(c)/I_ch(0)] for R, G, B and all ratio channels.

    Spectral transmittance: T(λ,c) = 10^(−ε·c·l) = exp(−ε·c·l·ln10)
    """
    I0 = np.array([np.trapezoid(phi_g * T_g[:, i], dx=1.0) for i in range(3)])

    result: dict[str, np.ndarray] = {
        ch: np.full(len(c_arr), np.nan)
        for ch in ("R", "G", "B", "BdivG", "RdivG", "RdivB", "GdivB")
    }

    for j, c in enumerate(c_arr):
        trans = np.exp(-eps_g * (c * l_cam) * LN10)
        for i, ch in enumerate(("R", "G", "B")):
            Ic = np.trapezoid(phi_g * T_g[:, i] * trans, dx=1.0)
            result[ch][j] = -np.log10(Ic / I0[i]) if Ic > 0 else np.nan
        result["BdivG"][j] = result["B"][j] - result["G"][j]
        result["RdivG"][j] = result["R"][j] - result["G"][j]
        result["RdivB"][j] = result["R"][j] - result["B"][j]
        result["GdivB"][j] = result["G"][j] - result["B"][j]

    return result


# ─── l_cam fitting ────────────────────────────────────────────────────────────


def fit_l_cam(
    cal: pd.DataFrame,
    phi_g: np.ndarray,
    T_g: np.ndarray,
    eps_g: np.ndarray,
    fit_channel: str = "BdivG",
    fit_max_um: float = 1000.0,
    fit_min_um: float = 62.5,
) -> tuple[float, float]:
    """
    Log-space grid search (0.005–20 cm) for l_cam that matches the empirical
    Beer-Lambert slope in the linear concentration range.

    Returns (l_cam_cm, empirical_slope_M).
    """
    emp = cal[
        (cal["channel"] == fit_channel)
        & (cal["concentration_um"] >= fit_min_um)
        & (cal["concentration_um"] <= fit_max_um)
    ].copy()
    if emp.empty:
        raise ValueError(
            f"No calibration data for channel '{fit_channel}' in "
            f"[{fit_min_um}, {fit_max_um}] µM.  "
            f"Available channels: {sorted(cal['channel'].unique())}"
        )
    c_M = emp["concentration_um"].to_numpy(dtype=float) * 1e-6
    A_emp = emp["absorbance_mean"].to_numpy(dtype=float)

    emp_slope = float(np.dot(c_M, A_emp) / np.dot(c_M, c_M))

    best_l, best_err = 0.1, np.inf
    for l_trial in np.logspace(-2.3, 1.3, 600):
        pred = predict_absorbance(c_M, phi_g, T_g, eps_g, l_trial)
        A_pred = pred[fit_channel]
        ok = np.isfinite(A_pred)
        if not ok.any():
            continue
        pred_slope = float(np.dot(c_M[ok], A_pred[ok]) / np.dot(c_M[ok], c_M[ok]))
        err = abs(pred_slope - emp_slope)
        if err < best_err:
            best_err = err
            best_l = l_trial

    return float(best_l), emp_slope


# ─── Calibration table: derive missing ratio channels ─────────────────────────


def _add_ratio_channel(cal: pd.DataFrame, ratio_ch: str) -> pd.DataFrame:
    """
    Derive a ratio-channel row set if not present in cal.

    ratio_ch must be one of BdivG, RdivG, RdivB, GdivB.
    Numerator and denominator channels are looked up from _RATIO_PAIRS.
    The denominator G is proxied by G1 if plain G is absent.
    std is propagated as sqrt(var_num + var_den) assuming independence.
    """
    if ratio_ch not in _RATIO_PAIRS:
        raise ValueError(f"Unknown ratio channel '{ratio_ch}'")
    if ratio_ch in cal["channel"].unique():
        return cal

    num_ch, den_ch = _RATIO_PAIRS[ratio_ch]

    # resolve G → G1 if G absent
    available = set(cal["channel"].unique())
    if num_ch not in available:
        alt = num_ch + "1"
        if alt in available:
            num_ch = alt
        else:
            print(f"  Warning: cannot derive {ratio_ch} — {num_ch} not in cal table")
            return cal
    if den_ch not in available:
        alt = den_ch + "1"
        if alt in available:
            den_ch = alt
        else:
            print(f"  Warning: cannot derive {ratio_ch} — {den_ch} not in cal table")
            return cal

    num = cal[cal["channel"] == num_ch].set_index("concentration_um")
    den = cal[cal["channel"] == den_ch].set_index("concentration_um")
    common = num.index.intersection(den.index)
    if common.empty:
        print(f"  Warning: no overlapping concentrations for {ratio_ch}")
        return cal

    rows = []
    for c in common:
        A_n = num.loc[c, "absorbance_mean"]
        A_d = den.loc[c, "absorbance_mean"]
        s_n = num.loc[c, "absorbance_std"]
        s_d = den.loc[c, "absorbance_std"]
        row = {
            "concentration_um": c,
            "channel": ratio_ch,
            "absorbance_mean": A_n - A_d,
            "absorbance_std": float(np.sqrt(s_n**2 + s_d**2)),
        }
        for extra_col in ("n_images", "n_replicates", "absorbance_sem"):
            if extra_col in num.columns:
                row[extra_col] = num.loc[c, extra_col]
        rows.append(row)

    new_rows = pd.DataFrame(rows)
    return pd.concat([cal, new_rows], ignore_index=True)


# ─── Camera spectral sensitivities ────────────────────────────────────────────

_DATA = Path(__file__).parent / "data"
SENS_WAVELENGTHS = np.arange(400, 710, 10, dtype=float)  # Tominaga grid, 31 points

TOMINAGA_CITATION = (
    "Tominaga, S.; Nishi, S.; Ohtera, R. Measurement and Estimation of Spectral "
    "Sensitivity Functions for Mobile Phone Cameras. Sensors 2021, 21(15), 4985. "
    "https://doi.org/10.3390/s21154985"
)
D65_CITATION = (
    "CIE standard illuminant D65. International Commission on Illumination (CIE), 2019. "
    "https://doi.org/10.25039/CIE.DS.hjfjmt59 (CC BY-SA 4.0)"
)


def tominaga_devices() -> list[str]:
    """Device keys of the bundled Tominaga et al. (2021) database, average first."""
    keys = sorted(p.stem for p in (_DATA / "sensitivity").glob("*.txt"))
    return ["average_all"] + [k for k in keys if k != "average_all"]


def load_tominaga(device: str) -> tuple[np.ndarray, np.ndarray]:
    """(wavelengths, S 31×3 R G B) for one bundled device."""
    S = np.loadtxt(_DATA / "sensitivity" / f"{device}.txt")
    return SENS_WAVELENGTHS.copy(), S


def load_sensitivity_csv(src) -> tuple[np.ndarray, np.ndarray]:
    """User sensitivity CSV: wavelength, R, G, B (header optional, any grid)."""
    df = _read_csv_numeric(src)
    if df.shape[1] < 4:
        raise ValueError("Sensitivity CSV needs 4 columns: wavelength, R, G, B.")
    df = df.sort_values(df.columns[0])
    return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1:4].to_numpy(float)


def load_d65() -> tuple[np.ndarray, np.ndarray]:
    """Bundled CIE D65 relative spectral power distribution."""
    return load_illuminant(_DATA / "illuminants" / "CIE_std_illum_D65.csv")


# ─── Convenience: everything on the integration grid ─────────────────────────


def model_curves(
    conc_um: np.ndarray,
    illum: tuple[np.ndarray, np.ndarray],
    sens: tuple[np.ndarray, np.ndarray],
    eps: tuple[np.ndarray, np.ndarray],
    l_cam: float,
) -> pd.DataFrame:
    """Predicted A per channel on a concentration grid (µM) as a long table."""
    phi_g = _to_grid(*illum)
    T_g = _sens_to_grid(*sens)
    eps_g = _to_grid(*eps)
    pred = predict_absorbance(np.asarray(conc_um) * 1e-6, phi_g, T_g, eps_g, l_cam)
    # predict_absorbance gives four of the six ratios; the other two follow the same
    # A_P − A_R definition.
    pred.setdefault("BdivR", pred["B"] - pred["R"])
    pred.setdefault("GdivR", pred["G"] - pred["R"])
    return pd.DataFrame(
        [
            {"concentration_um": c, "channel": ch, "absorbance": float(v[i])}
            for ch, v in pred.items()
            for i, c in enumerate(conc_um)
        ]
    )


def spectra_table(illum, sens, eps) -> pd.DataFrame:
    """φ, T_R, T_G, T_B and ε on the integration grid, each peak-normalised for plotting."""
    phi_g = _to_grid(*illum)
    T_g = _sens_to_grid(*sens)
    eps_g = _to_grid(*eps)

    def norm(v):
        m = np.nanmax(v)
        return v / m if m > 0 else v

    return pd.DataFrame(
        {
            "wavelength_nm": _GRID,
            "Illuminant φ": norm(phi_g),
            "Camera R": norm(T_g[:, 0]),
            "Camera G": norm(T_g[:, 1]),
            "Camera B": norm(T_g[:, 2]),
            "Analyte ε": norm(eps_g),
        }
    )


def calibration_for_model(cal: pd.DataFrame) -> pd.DataFrame:
    """Empirical calibration table in the model's channel names (G ← mean of G1, G2).

    RAW calibrations report the two Bayer greens separately; the model has one
    G. Measured ratio channels (BdivG) are kept as measured; missing ones are
    derived from the per-channel means.
    """
    cal = cal.copy()
    greens = cal[cal["channel"].isin(["G1", "G2"])]
    if not greens.empty and "G" not in set(cal["channel"]):
        g = (
            greens.groupby("concentration_um")
            .agg(
                absorbance_mean=("absorbance_mean", "mean"),
                absorbance_std=("absorbance_std", "mean"),
            )
            .reset_index()
        )
        g["channel"] = "G"
        cal = pd.concat([cal, g], ignore_index=True)
    for ratio in _RATIO_PAIRS:
        cal = _add_ratio_channel(cal, ratio)
    return cal


def invert(a_obs: np.ndarray, conc_um: np.ndarray, a_model: np.ndarray) -> np.ndarray:
    """Concentration whose modelled absorbance equals the observed one (manuscript Eq. 19).

    Same operation as forward_model.py plot_correction: the model curve is made
    monotonic with a running maximum, then interpolated inversely.
    """
    a_mono = np.maximum.accumulate(np.asarray(a_model, dtype=float))
    return np.interp(np.asarray(a_obs, dtype=float), a_mono, np.asarray(conc_um, dtype=float))
