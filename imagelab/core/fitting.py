# Copyright 2024 F. Javier del Campo
# Licensed under the Apache License, Version 2.0

"""
fitting.py — linear regression helpers for Beer-Lambert calibration.
"""

from __future__ import annotations

import numpy as np


def linfit(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """y = a*x + b. Returns (slope, intercept, R²)."""
    xm, ym = np.mean(x), np.mean(y)
    ss_xx = float(np.sum((x - xm) ** 2))
    if ss_xx == 0:
        return 0.0, float(ym), 0.0
    a = float(np.sum((x - xm) * (y - ym)) / ss_xx)
    b = float(ym - a * xm)
    y_pred = a * x + b
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - ym) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return a, b, r2


def linfit_zero(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """y = a*x. Returns (slope, uncentred R²).

    Through the origin the model has no mean term, so R² is taken about zero
    (1 − SS_res/Σy²). The centred form can go negative for a good fit.
    """
    denom = float(np.dot(x, x))
    if denom == 0:
        return 0.0, 0.0
    a = float(np.dot(x, y) / denom)
    y_pred = a * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.dot(y, y))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return a, r2


# Two-sided 95% t critical values (t_0.975) by degrees of freedom (no scipy dependency).
# Exact for 1-30; 40, 60 and 120 cover larger fits.
_T95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
    40: 2.021,
    60: 2.000,
    120: 1.980,
}


def t95(dof: int) -> float:
    """Two-sided 95% Student-t critical value for `dof` (table lookup, no scipy).

    Between tabulated values it uses the next LOWER tabulated dof, whose t is
    larger, so confidence intervals err on the wide (conservative) side.
    """
    if dof <= 0:
        return float("nan")
    return _T95[max(k for k in _T95 if k <= dof)]


def regression_stats(x: np.ndarray, y: np.ndarray, force_zero: bool = False) -> dict:
    """Full calibration regression statistics.

    Returns slope, intercept, r2, plus:
      s_yx        — residual standard error of the regression
      slope_se    — standard error of the slope
      slope_ci95  — half-width of the 95% confidence interval (t-based)
      lod, loq    — 3.3·s_yx/|slope| and 10·s_yx/|slope| (ICH Q2: σ = residual SD)
      x_mean, y_mean, ss_xx — what inverse prediction needs (see predict_sd)
      residuals   — y − y_pred for each fitted point
    """
    n = len(x)
    if force_zero:
        slope, r2 = linfit_zero(x, y)
        intercept = 0.0
        dof = n - 1
    else:
        slope, intercept, r2 = linfit(x, y)
        dof = n - 2

    y_pred = slope * x + intercept
    residuals = y - y_pred
    s_yx = float(np.sqrt(np.sum(residuals**2) / dof)) if dof > 0 else float("nan")

    ss_xx = float(np.dot(x, x)) if force_zero else float(np.sum((x - np.mean(x)) ** 2))
    slope_se = s_yx / np.sqrt(ss_xx) if ss_xx > 0 else float("nan")
    intercept_se = (
        0.0
        if force_zero
        else s_yx * np.sqrt(np.sum(x**2) / (n * ss_xx))
        if ss_xx > 0
        else float("nan")
    )

    tcrit = t95(dof)
    # |slope|: a channel whose signal falls with concentration (e.g. R/G) is as usable.
    lod = 3.3 * s_yx / abs(slope) if slope != 0 else float("nan")
    loq = 10.0 * s_yx / abs(slope) if slope != 0 else float("nan")

    return {
        "slope": slope,
        "intercept": intercept,
        "r2": r2,
        "s_yx": s_yx,
        "slope_se": float(slope_se),
        "intercept_se": float(intercept_se),
        "slope_ci95": float(tcrit * slope_se),
        "dof": int(dof),
        "lod": float(lod),
        "loq": float(loq),
        "x_mean": float(np.mean(x)),
        "y_mean": float(np.mean(y)),
        "ss_xx": ss_xx,
        "residuals": residuals,
    }


def predict_sd(
    y0: np.ndarray | float,
    m: int,
    slope: float,
    s_yx: float,
    n: int,
    y_mean: float,
    ss_xx: float,
    force_zero: bool = False,
) -> np.ndarray:
    """SD of a concentration read back from the line (inverse prediction).

    s_x0 = (s_yx/|b|)·sqrt(1/m + 1/n + (y0 − ȳ)²/(b²·Sxx)), with m readings of
    the unknown and n fitted points (standard inverse-prediction error; Miller &
    Miller, Statistics and Chemometrics for Analytical Chemistry). Through the origin there
    is no intercept to estimate: 1/n drops and Sxx = Σx², ȳ = 0.
    """
    y0 = np.asarray(y0, dtype=float)
    if slope == 0 or ss_xx <= 0:
        return np.full(y0.shape, np.nan)
    term_n = 0.0 if force_zero else 1.0 / n
    ym = 0.0 if force_zero else y_mean
    return (s_yx / abs(slope)) * np.sqrt(1.0 / m + term_n + (y0 - ym) ** 2 / (slope**2 * ss_xx))


def blank_lod(blank_absorbances: dict[str, list[float]], slope: float) -> dict[str, float]:
    """LOD/LOQ from blank replicates: 3.3·s_blank/|b| and 10·s_blank/|b|.

    blank_absorbances maps each set to the absorbances of its blanks against
    their own mean. Sets are pooled (Σ(A − Ā_set)² / Σ(n_set − 1)) so that
    set-to-set offsets, which each set's own blank removes, do not count.
    Needs at least one set with two blanks; otherwise NaN.
    """
    ss, dof = 0.0, 0
    for vals in blank_absorbances.values():
        a = np.asarray(vals, dtype=float)
        a = a[np.isfinite(a)]
        if a.size > 1:
            ss += float(np.sum((a - a.mean()) ** 2))
            dof += a.size - 1
    nan = float("nan")
    if dof == 0 or slope == 0:
        return {"s_blank": nan, "blank_dof": dof, "lod_blank": nan, "loq_blank": nan}
    s = float(np.sqrt(ss / dof))
    return {
        "s_blank": s,
        "blank_dof": dof,
        "lod_blank": 3.3 * s / abs(slope),
        "loq_blank": 10.0 * s / abs(slope),
    }


AUTO_FIT_RULE = (
    "Mandel curvature test (ISO 8466-2): starting from all standards, drop the highest "
    "while a quadratic fits significantly better than a line (F test, 95%); never below 3."
)


def curvature_significant(x: np.ndarray, y: np.ndarray) -> bool:
    """Mandel's test: does a quadratic fit (x, y) significantly better than a line?

    F = (SS_lin − SS_quad) / (SS_quad / (n − 3)) against F(1, n − 3) at 95 %,
    which equals t95(n − 3)², so no scipy is needed. Needs ≥ 4 points.
    """
    n = len(x)
    if n < 4:
        return False
    xc = (x - x.mean()) / (x.std() or 1.0)  # centred and scaled: well-conditioned x²
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    ss = []
    for deg in (1, 2):
        coef = np.polyfit(xc, y, deg)
        ss.append(float(np.sum((y - np.polyval(coef, xc)) ** 2)))
    ss_lin, ss_quad = ss
    tiny = 1e-12 * max(ss_tot, 1e-300)  # noise-free data: compare against round-off
    if ss_lin <= tiny:
        return False
    if ss_quad <= tiny:
        return True
    f = (ss_lin - ss_quad) / (ss_quad / (n - 3))
    return f > t95(n - 3) ** 2


def auto_fit_mask(x: np.ndarray, y: np.ndarray, max_fit_conc: float | None) -> np.ndarray:
    """Boolean mask of points to fit.

    With max_fit_conc: simple threshold. Without: the full set is evaluated
    first and kept unless curvature is significant (see AUTO_FIT_RULE); the
    highest concentration is then dropped and the test repeated, keeping ≥ 3.
    """
    if max_fit_conc is not None:
        return x <= max_fit_conc
    order = np.argsort(x, kind="stable")
    keep = len(x)
    while keep > 3 and curvature_significant(x[order[:keep]], y[order[:keep]]):
        keep -= 1
    mask = np.zeros(len(x), dtype=bool)
    mask[order[:keep]] = True
    return mask
