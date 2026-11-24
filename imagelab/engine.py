"""
engine.py — everything the Streamlit UI does that is not drawing widgets.

Uploaded images are staged into a scratch folder under the filename
convention imagelab.core.naming parses (``blank_*``, ``<c>uM_*``), then run
through the same calls, in the same order, as the s02_calibrate stage of the
pipeline behind the publication. The UI never computes absorbance or fits.

Inputs:  uploaded image bytes, a per-file role/concentration table, an ROI.
Outputs: one results folder — absorbance_table.csv, calibration_table.csv,
         fit_results.csv, residuals.csv, the calibration plots,
         beer_lambert_summary.md and imagelab_manifest.yaml (inputs with
         SHA-256, size and format, parameters, software and library versions) —
         downloadable as a zip. Every other CSV the app exports starts with a
         commented provenance header (provenance_csv).
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import os
import platform
import shutil
import tempfile
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw

from . import __version__, theme
from .core import VENDORED_FROM, calibration, images, naming, plotting
from .core.fitting import AUTO_FIT_RULE, predict_sd

ROLES = ("sample", "blank", "dark", "exclude")

# Concentrations closer than this (relative) are one standard written two ways
# ('7,812µM', '7.8', '7.8125'): merged, and every merge is reported. Between this
# and naming.GROUP_TOL they are kept apart and the user is told to confirm.
MERGE_TOL = 0.01


@dataclass
class Workspace:
    """Per-session scratch folder: uploads/<set>/, unknowns/, staged/, results/.

    Unknowns live outside uploads/ on purpose: everything under uploads/ is
    read as a calibration set.
    """

    root: Path = field(default_factory=lambda: Path(tempfile.mkdtemp(prefix="imagelab_")))
    # SHA-256 of what was last written to each path, so a re-upload is compared by content.
    hashes: dict[Path, str] = field(default_factory=dict)

    @property
    def uploads(self) -> Path:
        return self.root / "uploads"

    @property
    def results(self) -> Path:
        return self.root / "results"

    @property
    def staged(self) -> Path:
        return self.root / "staged"

    @property
    def unknowns(self) -> Path:
        return self.root / "unknowns"

    def save_upload(self, set_name: str, filename: str, data: bytes) -> Path:
        """Write one uploaded file under uploads/<set>/ (idempotent)."""
        return self._save(self.uploads / set_name, filename, data)

    def save_unknowns(self, files: list[tuple[str, bytes]]) -> list[Path]:
        """Replace the contents of unknowns/ with these (filename, bytes) pairs."""
        shutil.rmtree(self.unknowns, ignore_errors=True)
        return [self._save(self.unknowns, name, data) for name, data in files]

    def remove(self, path: Path) -> None:
        """Delete one file and forget its hash; its folder goes too once empty."""
        path.unlink(missing_ok=True)
        self.hashes.pop(path, None)
        with contextlib.suppress(OSError):  # rmdir fails while other files remain
            path.parent.rmdir()

    def reset(self) -> None:
        """Delete everything in the workspace."""
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.hashes.clear()

    def _save(self, folder: Path, filename: str, data: bytes) -> Path:
        """Write data to folder/<basename> unless the same bytes are already there.

        Compared by SHA-256, not size: uncompressed DNGs of one camera all have
        the same size, so a replaced file of the same name would otherwise be kept.
        """
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / Path(filename).name  # basename only: no '../' escapes
        digest = hashlib.sha256(data).hexdigest()
        if not p.exists() or self.hashes.get(p) != digest:
            p.write_bytes(data)
            self.hashes[p] = digest
        return p


def sync_uploads(
    ws: Workspace, saved: dict[tuple[int, str], Path], current: dict[int, list]
) -> list[Path]:
    """Make uploads/ mirror the uploaders: write new files, delete removed ones.

    saved maps (uploader index, file_id) → the path written for it, and is
    updated in place. current maps uploader index → the files it holds now
    (objects with file_id, name and getvalue(), like Streamlit's UploadedFile);
    an uploader absent from current, e.g. after the number of sets was reduced,
    counts as empty. Only files that came from an uploader are ever deleted.
    Returns the deleted paths.
    """
    live: dict[tuple[int, str], object] = {}
    for i, files in current.items():
        for u in files:
            key = (i, u.file_id)
            if key not in saved:  # a new file_id means new bytes; only then hash and write
                saved[key] = ws.save_upload(f"set{i + 1}", u.name, u.getvalue())
            live[key] = u
    kept = {saved[k] for k in live}
    removed: list[Path] = []
    for key in [k for k in saved if k not in live]:
        p = saved.pop(key)
        if p in kept:
            # Two uploads of one name share a path: rewrite it from the one that stays.
            for k, u in live.items():
                if saved[k] == p:
                    ws.save_upload(p.parent.name, u.name, u.getvalue())
        elif p not in removed:
            ws.remove(p)
            removed.append(p)
    return removed


# ─── Filename guesses (user can override every one in the UI) ────────────────


def guess_role(filename: str) -> tuple[str, float | None]:
    """(role, concentration µM) from the raw-image-analysis naming convention."""
    stem = Path(filename).stem
    if naming.is_blank(stem):
        return "blank", None
    if naming.is_dark(stem):
        return "dark", None
    return "sample", naming.parse_concentration_um(stem)


def _fmt_conc(c: float) -> str:
    """Plain decimal for a filename: 7.8125 → '7.8125', 1000.0 → '1000' (never 1e+03)."""
    s = f"{c:.6f}".rstrip("0").rstrip(".")
    return s or "0"


# ─── Validation ──────────────────────────────────────────────────────────────

UNSUPPORTED = "unsupported: "

JPEG_WARNING = (
    "JPEG images carry the camera's tone curve and local processing. Undoing the sRGB "
    "transfer function does not remove them, so absorbance is not linear in concentration "
    "(see Table 1 of the accompanying article). Use RAW (DNG) files for quantitative work."
)


def read_errors() -> tuple[type[Exception], ...]:
    """Exceptions a damaged image raises: Pillow (OSError), tifffile and rawpy."""
    import rawpy

    return (ValueError, OSError, rawpy.LibRawError)


def file_format(path: Path) -> str:
    """Comparable format label ('RAW', 'JPEG 8-bit'...) or 'unsupported: <reason>'.

    The whole file is decoded, not only its header: a truncated JPEG or DNG has
    a valid header and fails only when its pixels are read.
    """
    try:
        fmt = images.describe_format(path)
    except images.UnsupportedImage as exc:
        return UNSUPPORTED + str(exc)
    except Exception:  # noqa: BLE001 — any unreadable file is reported, not raised
        return UNSUPPORTED + f"{path.name}: not an image file, or a damaged one."
    try:
        if fmt == "RAW":
            import rawpy

            with rawpy.imread(str(path)) as raw:
                _ = raw.raw_image_visible  # forces the unpack that a truncated file fails
        else:
            images.read_rgb(path)
    except images.UnsupportedImage as exc:
        return UNSUPPORTED + str(exc)
    except Exception:  # noqa: BLE001
        return UNSUPPORTED + (
            f"{path.name}: the file is damaged or incomplete (its pixels cannot be read). "
            "Upload it again from the original."
        )
    return fmt


def format_channels(fmt: str | None) -> list[str]:
    """Sensor channels of a format label: R, G1, G2, B for RAW; R, G, B otherwise."""
    return ["R", "G1", "G2", "B"] if fmt == "RAW" else ["R", "G", "B"]


def calibration_format(meta: pd.DataFrame) -> str | None:
    """The one readable format of the images in use, or None if none or several."""
    if meta.empty:
        return None
    used = meta[(meta["role"] != "exclude") & ~meta["format"].str.startswith(UNSUPPORTED)]
    formats = set(used["format"])
    return formats.pop() if len(formats) == 1 else None


def validate(meta: pd.DataFrame) -> tuple[list[str], list[str]]:
    """(errors, warnings) for the file table before anything is run.

    With a 'format' column (from file_format) it also rejects unreadable
    files and calibrations that mix formats or bit depths across sets.
    """
    errors: list[str] = []
    warnings: list[str] = []
    if meta.empty:
        return ["No images uploaded yet."], []
    if "format" in meta:
        used = meta[meta["role"] != "exclude"]
        bad = used[used["format"].str.startswith(UNSUPPORTED)]
        for _, r in bad.iterrows():
            errors.append(
                f"{r['set']} / {r['format'][len(UNSUPPORTED) :]} Mark it 'exclude' or remove it."
            )
        formats = sorted(set(used["format"]) - set(bad["format"]))
        if len(formats) > 1:
            errors.append(
                "The calibration mixes image formats (" + ", ".join(formats) + "). "
                "Absorbances are not comparable across formats or bit depths; use one format "
                "for every set."
            )
        if any(f.startswith("JPEG") for f in formats):
            warnings.append(JPEG_WARNING)
    for set_name, grp in meta.groupby("set", sort=True):
        used = grp[grp["role"] != "exclude"]
        blanks = used[used["role"] == "blank"]
        samples = used[used["role"] == "sample"]
        if blanks.empty:
            errors.append(f"{set_name}: no blank marked.")
        bad = samples[~(samples["conc_um"] > 0)]
        if not bad.empty:
            errors.append(
                f"{set_name}: concentration missing for " + ", ".join(bad["file"].tolist())
            )
        if len(samples) < 2:
            warnings.append(f"{set_name}: fewer than 2 standards — this set adds little.")
        kinds = {images.is_raw(Path(f)) for f in used["file"]}
        if len(kinds) > 1:
            errors.append(
                f"{set_name}: mixes RAW and JPEG/PNG/TIFF. Absorbances are not comparable "
                "across formats; put them in separate sets."
            )
    concs = meta.loc[meta["role"] == "sample", "conc_um"]
    merges, close = concentration_groups(concs[concs > 0].tolist())
    n_conc = len(set(concs[concs > 0])) - len(merges)
    if 0 < n_conc < 3:
        warnings.append(f"Only {n_conc} distinct concentrations — a linear fit needs ≥ 3.")
    for c, g in merges:
        warnings.append(
            f"{c:g} and {g:g} µM differ by {100 * abs(c - g) / g:.2g} % and are treated as "
            f"one standard ({g:g} µM)."
        )
    for a, b in close:
        warnings.append(
            f"{a:g} and {b:g} µM differ by {100 * abs(a - b) / min(a, b):.2g} % and are kept as "
            "two standards. If they are the same solution, give them the same value in the table."
        )
    return errors, warnings


def concentration_groups(concs: list[float]) -> tuple[list[tuple[float, float]], list]:
    """(merged pairs, near pairs) among distinct concentrations.

    Merged: within MERGE_TOL of an earlier value, as calibration will merge
    them (value, merged-into). Near: within naming.GROUP_TOL but not merged;
    the reference pipeline merged these silently (REVIEW.md finding 14).
    """
    distinct = sorted(set(concs))
    canonical: list[float] = []
    merges = []
    for c in distinct:
        g = naming.group_conc(c, canonical, MERGE_TOL)
        if g == c:
            canonical.append(c)
        else:
            merges.append((c, g))
    close = [
        (a, b)
        for i, a in enumerate(canonical)
        for b in canonical[i + 1 :]
        if abs(a - b) / min(a, b) < naming.GROUP_TOL
    ]
    return merges, close


def roi_errors(
    dims: dict[str, tuple[int, int]], roi: tuple[int, int, int, int] | None
) -> list[str]:
    """One message per image (label → viewer (w, h)) that does not contain the whole ROI."""
    if roi is None:
        return []
    out = []
    for label, size in dims.items():
        try:
            images.check_roi(roi, size, label)
        except ValueError as exc:
            out.append(str(exc))
    return out


# ─── Staging ─────────────────────────────────────────────────────────────────


def _link(dst: Path, src: Path) -> None:
    """Point dst at src without changing src: symlink, else hard link, else copy.

    Windows refuses symlinks without Developer Mode or admin rights.
    """
    src = src.resolve()
    try:
        dst.symlink_to(src)
    except OSError:
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def stage_sets(ws: Workspace, meta: pd.DataFrame) -> tuple[list[Path], dict[str, str]]:
    """Link uploads into staged/<set>/ under parseable names.

    Returns (set_dirs, staged_name → original_name). Links (see _link) keep it cheap
    for 25 MB RAW files; the original bytes are never copied or modified.
    """
    shutil.rmtree(ws.staged, ignore_errors=True)
    name_map: dict[str, str] = {}
    set_dirs: list[Path] = []
    for set_name, grp in meta.groupby("set", sort=True):
        d = ws.staged / set_name
        d.mkdir(parents=True, exist_ok=True)
        for _, r in grp.iterrows():
            if r["role"] == "exclude":
                continue
            src = ws.uploads / set_name / r["file"]
            stem, ext = src.stem, src.suffix
            if r["role"] == "blank":
                new = f"blank_{stem}{ext}"
            elif r["role"] == "dark":
                new = f"dark_{stem}{ext}"
            else:
                new = f"{_fmt_conc(float(r['conc_um']))}uM_{stem}{ext}"
            _link(d / new, src)
            name_map[new] = r["file"]
        set_dirs.append(d)
    return set_dirs, name_map


# ─── Common-mode correction (ratio channels) ─────────────────────────────────

RATIO_LABELS = {  # channel name → label; A_P/R = A_P − A_R (manuscript Eq. 15)
    "BdivG": "B/G",
    "BdivR": "B/R",
    "RdivG": "R/G",
    "RdivB": "R/B",
    "GdivB": "G/B",
    "GdivR": "G/R",
}


def add_ratio_rows(rows: list[dict], ratios: list[str]) -> list[dict]:
    """Append per-image ratio-channel rows: A_P/R = −log10[(P_s/P_b) / (R_s/R_b)].

    Any multiplicative factor shared by both channels between blank and sample
    (illumination drift, exposure) cancels exactly. G is the mean of G1 and G2
    for RAW data, as in the reference pipeline. Channels already produced by
    calibration.process_set (BdivG) are left as computed there.
    """
    have = {r["channel"] for r in rows}
    want = [ch for ch in ratios if ch not in have]
    if not want:
        return rows
    by_img: dict[tuple, dict[str, tuple[float, float]]] = {}
    meta: dict[tuple, dict] = {}
    for r in rows:
        key = (r["set"], r["filename"])
        by_img.setdefault(key, {})[r["channel"]] = (r["raw_mean"], r["blank_mean"])
        meta[key] = {k: r[k] for k in ("filename", "set", "role", "concentration_um") if k in r}
    out = list(rows)
    for key, ch in by_img.items():
        if "G" not in ch:
            greens = [v for k, v in ch.items() if k in ("G1", "G2")]
            if greens:
                ch["G"] = (
                    float(np.mean([g[0] for g in greens])),
                    float(np.mean([g[1] for g in greens])),
                )
        for name in want:
            p_ch, r_ch = name.split("div")
            if p_ch not in ch or r_ch not in ch:
                continue
            (ps, pb), (rs, rb) = ch[p_ch], ch[r_ch]
            if min(pb, rs, rb) <= 0 or ps <= 0:
                continue
            t = (ps / pb) / (rs / rb)
            out.append(
                {
                    **meta[key],
                    "channel": name,
                    "raw_mean": ps / rs,
                    "blank_mean": pb / rb,
                    "transmittance": t,
                    "absorbance": float(-np.log10(t)),
                }
            )
    return out


# ─── Calibration (mirrors s02_calibrate/calibrate.py, single ROI) ─────────────


def run_calibration(
    ws: Workspace,
    set_dirs: list[Path],
    roi: tuple[int, int, int, int] | None,
    force_zero: bool,
    max_fit_conc: float | None,
    highlight: str = "B",
    unit: str = "µM",
    ratios: list[str] | None = None,
    name_map: dict[str, str] | None = None,
    clip_black: bool = True,
) -> dict:
    """Absorbance → calibration table → per-channel fit → plots and summary.

    Dark frames are used when the staged sets contain any (role 'dark').
    clip_black=False averages RAW pixels before clipping at the black level
    (opt-in: the reference pipeline clips first).

    Returns {"ok", "dir", "log", "warnings", "format", "fit_rule"}. The console
    output of the core functions is captured as the log, so the user sees
    exactly what the pipeline reports; warnings repeats, in plain words, every
    clipped ROI and every row that could not enter the calibration.
    """
    out = ws.results
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            rows: list[dict] = []
            for sd in set_dirs:
                rows.extend(
                    calibration.process_set(sd, roi, group_tol=MERGE_TOL, clip_black=clip_black)
                )
            rows = add_ratio_rows(rows, ratios or [])
            if not rows:
                return {"ok": False, "dir": out, "log": log.getvalue() + "\nNo data collected."}
            merges = calibration.normalise_concentrations(rows, MERGE_TOL)
            df_img = pd.DataFrame(rows)
            df_img.to_csv(out / "absorbance_table.csv", index=False, float_format="%.6f")
            warnings = quality_warnings(df_img, name_map or {})
            warnings += [f"{c:g} µM merged into {g:g} µM (same standard)." for c, g in merges]
            for w in warnings:
                print(f"[image-lab] WARNING: {w}")

            calib_df = calibration.build_calibration_table(df_img)
            calib_df.to_csv(out / "calibration_table.csv", index=False, float_format="%.6f")

            channels = plotting.order_channels(calib_df["channel"].unique().tolist())
            fit_results, residual_rows = calibration.fit_channels(
                calib_df, channels, max_fit_conc, force_zero, df_img
            )
            pd.DataFrame(
                [{"channel": ch, **fr, "force_zero": force_zero} for ch, fr in fit_results.items()]
            )[FIT_COLUMNS].to_csv(out / "fit_results.csv", index=False, float_format="%.6g")
            res_df = pd.DataFrame(residual_rows)
            res_df.to_csv(out / "residuals.csv", index=False, float_format="%.6g")

            with theme.mpl_style():
                plotting.plot_residuals(res_df, channels, out / "residuals_plot.png", unit=unit)
                plotting.plot_panels(
                    calib_df, channels, fit_results, out / "beer_lambert_plot.png",
                    highlight=highlight, force_zero=force_zero, unit=unit,
                )  # fmt: skip
                plotting.plot_log_overlay(
                    calib_df, channels, out / "beer_lambert_log_plot.png",
                    highlight=highlight, unit=unit,
                )  # fmt: skip
                plotting.plot_linear_overlay(
                    calib_df, channels, fit_results, out / "beer_lambert_linear_plot.png",
                    highlight=highlight, force_zero=force_zero, unit=unit,
                )  # fmt: skip
            fmt = images.describe_format(next(set_dirs[0].iterdir()))
            fit_rule = (
                f"standards up to {max_fit_conc:g} µM, set by the user."
                if max_fit_conc is not None
                else AUTO_FIT_RULE
            )
            n_dark = sum(1 for sd in set_dirs for f in sd.iterdir() if naming.is_dark(f.stem))
            notes = []
            if n_dark:
                notes.append(f"Dark correction: {n_dark} dark frame(s), ROI means subtracted "
                             "from every blank and standard of their set.")  # fmt: skip
            if fmt == "RAW":
                notes.append(
                    "RAW pixels below the black level: "
                    + ("clipped to 0 before averaging." if clip_black else "kept in the mean.")
                )
            calibration.write_summary(
                calib_df, fit_results, channels, len(set_dirs), roi,
                out / "beer_lambert_summary.md", force_zero, image_format=fmt,
                fit_rule=fit_rule, extra_notes=notes,
            )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 — shown in the UI log, never swallowed
        return {"ok": False, "dir": out, "log": log.getvalue() + f"\nERROR: {exc}"}
    return {
        "ok": True,
        "dir": out,
        "log": log.getvalue(),
        "warnings": warnings,
        "format": fmt,
        "fit_rule": fit_rule,
    }


FIT_COLUMNS = [
    "channel", "slope", "slope_se", "slope_ci95", "intercept", "intercept_se", "r2", "s_yx",
    "lod", "loq", "s_blank", "blank_dof", "lod_blank", "loq_blank", "dof", "min_fit_conc",
    "max_fit_conc", "n_fit_points", "x_mean", "y_mean", "ss_xx", "force_zero",
]  # fmt: skip


def quality_warnings(df_img: pd.DataFrame, name_map: dict[str, str]) -> list[str]:
    """Plain-language list of clipped ROIs and of rows left out of the calibration."""
    out: list[str] = []
    lim = images.CLIP_WARN_FRACTION
    direct = df_img[df_img["n_px"].notna()] if "n_px" in df_img else df_img.iloc[0:0]
    for (set_name, fname), grp in direct.groupby(["set", "filename"], sort=True):
        label = f"{set_name} / {name_map.get(fname, fname)}"
        for col, what in (
            ("frac_saturated", "saturated"),
            ("frac_dark", "at the black level"),
            ("blank_frac_saturated", "saturated in the blank of this set"),
            ("blank_frac_dark", "at the black level in the blank of this set"),
        ):
            hit = grp[grp[col].astype(float) > lim]
            if not hit.empty:
                worst = hit[col].astype(float).max()
                out.append(
                    f"{label}: up to {100 * worst:.2f}% of ROI pixels {what} "
                    f"(channels {', '.join(hit['channel'])}); those absorbances are biased."
                )
    lost = df_img[df_img["absorbance"].isna()]
    for _, r in lost.iterrows():
        out.append(
            f"{r['set']} / {name_map.get(r['filename'], r['filename'])}, channel "
            f"{r['channel']}: no absorbance (sample or blank signal ≤ 0); left out of the fit."
        )
    return list(dict.fromkeys(out))  # blank warnings repeat per sample; keep one


def load_results(out: Path, name_map: dict[str, str]) -> dict[str, pd.DataFrame]:
    """Read the s02 CSVs; restore original filenames in the per-image table."""
    res = {
        "absorbance": pd.read_csv(out / "absorbance_table.csv"),
        "calibration": pd.read_csv(out / "calibration_table.csv"),
        "fit": pd.read_csv(out / "fit_results.csv"),
        "residuals": pd.read_csv(out / "residuals.csv"),
    }
    res["absorbance"]["filename"] = res["absorbance"]["filename"].map(lambda n: name_map.get(n, n))
    return res


def write_manifest(
    ws: Workspace,
    meta: pd.DataFrame,
    name_map: dict[str, str],
    params: dict,
    warnings: list[str] | None = None,
) -> Path:
    """imagelab_manifest.yaml: every input file with SHA-256, format, size, role, [c]."""
    inv = {v: k for k, v in name_map.items()}
    files = []
    for _, r in meta.iterrows():
        p = ws.uploads / r["set"] / r["file"]
        fmt = r["format"] if "format" in r else file_format(p)
        files.append(
            {
                "set": r["set"],
                "file": r["file"],
                "format": fmt,
                "size_px": _dims(p, fmt),
                "role": r["role"],
                "conc_um": None if pd.isna(r["conc_um"]) else float(r["conc_um"]),
                "staged_as": inv.get(r["file"]),
                "sha256": sha256(p),
            }
        )
    record = {
        **provenance(),
        "parameters": params,
        "warnings": warnings or [],
        "files": files,
    }
    path = ws.results / "imagelab_manifest.yaml"
    path.write_text(yaml.safe_dump(record, sort_keys=False, allow_unicode=True), "utf-8")
    return path


def _dims(p: Path, fmt: str) -> list[int] | None:
    """[width, height] as displayed, or None for an unreadable file."""
    if fmt.startswith(UNSUPPORTED):
        return None
    return list(images.probe_dims(p))


def sha256(p: Path) -> str:
    """SHA-256 of a file, read in chunks (RAW files are tens of MB)."""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_LIBRARIES = ("numpy", "pandas", "Pillow", "rawpy", "tifffile", "matplotlib", "streamlit")


def provenance() -> dict:
    """Tool, core, Python and library versions, plus the UTC time of the export."""
    from importlib.metadata import PackageNotFoundError, version

    libs = {}
    for name in _LIBRARIES:
        try:
            libs[name] = version(name)
        except PackageNotFoundError:
            libs[name] = None
    return {
        "tool": "image-lab",
        "version": __version__,
        "core": VENDORED_FROM,
        "python": platform.python_version(),
        "libraries": libs,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def provenance_csv(df: pd.DataFrame, record: dict) -> str:
    """CSV text preceded by provenance() plus `record` as '# '-commented YAML.

    pandas reads it back with read_csv(..., comment='#'); spreadsheets show
    the header as text rows above the table.
    """
    head = yaml.safe_dump({**provenance(), **record}, sort_keys=False, allow_unicode=True)
    lines = "".join(f"# {ln}\n" for ln in head.splitlines())
    return lines + df.to_csv(index=False)


def file_record(paths: list[Path], names: list[str] | None = None) -> list[dict]:
    """[{file, sha256}] for exported provenance; names override the on-disk names."""
    names = names or [p.name for p in paths]
    return [{"file": n, "sha256": sha256(p)} for n, p in zip(names, paths)]


# ─── Configurations (save and load) ──────────────────────────────────────────

CONFIG_KIND = "image-lab configuration"
# Parameters a configuration restores; a calibration manifest carries the same keys.
CONFIG_KEYS = (
    "roi_viewer_xywh", "roi_source", "force_zero", "max_fit_conc_um", "highlight_channel",
    "ratio_channels", "raw_clip_below_black",
)  # fmt: skip


def config_yaml(ws: Workspace, meta: pd.DataFrame, params: dict) -> str:
    """Roles, concentrations, ROI and calibration settings as YAML (no image data).

    Same layout as imagelab_manifest.yaml (parameters + files), so a manifest
    can be loaded as a configuration too. Each file keeps its SHA-256, so a
    different image under the same name is noticed on loading.
    """
    files = []
    for _, r in meta.iterrows():
        p = ws.uploads / r["set"] / r["file"]
        files.append(
            {
                "set": r["set"],
                "file": r["file"],
                "role": r["role"],
                "conc_um": None if pd.isna(r["conc_um"]) else float(r["conc_um"]),
                "sha256": ws.hashes.get(p) or (sha256(p) if p.exists() else None),
            }
        )
    record = {
        "kind": CONFIG_KIND,
        "version": __version__,
        "parameters": {k: params.get(k) for k in CONFIG_KEYS},
        "files": files,
    }
    return yaml.safe_dump(record, sort_keys=False, allow_unicode=True)


def parse_config(text: str) -> tuple[dict[tuple[str, str], dict], dict, list[dict]]:
    """(edits {(set, file): {role, conc_um}}, parameters, file records) from a saved
    configuration or a calibration manifest. Raises ValueError with the reason."""
    try:
        doc = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ValueError(f"Not a valid YAML file: {exc}") from exc
    files = doc.get("files") if isinstance(doc, dict) else None
    if not isinstance(files, list):
        raise ValueError(  # noqa: TRY004 — a bad upload, reported to the user like the rest
            "Not an image-lab configuration or manifest: no 'files' list."
        )
    edits: dict[tuple[str, str], dict] = {}
    for f in files:
        if not isinstance(f, dict) or not {"set", "file", "role"} <= f.keys():
            raise ValueError(f"File entry without set, file and role: {f!r}")
        if f["role"] not in ROLES:
            raise ValueError(f"{f['set']} / {f['file']}: unknown role {f['role']!r}.")
        conc = f.get("conc_um")
        edits[(str(f["set"]), str(f["file"]))] = {
            "role": f["role"],
            "conc_um": None if conc is None else float(conc),
        }
    raw = doc.get("parameters") or {}
    params = {k: raw.get(k) for k in CONFIG_KEYS}
    r = params["roi_viewer_xywh"]
    if r is not None:
        if not (isinstance(r, list) and len(r) == 4 and all(isinstance(v, int) for v in r)):
            raise ValueError(f"ROI must be four integers [x, y, w, h], not {r!r}.")
        if r[2] < 1 or r[3] < 1 or r[0] < 0 or r[1] < 0:
            raise ValueError(f"ROI {r} has a negative origin or an empty size.")
    unknown = set(params["ratio_channels"] or []) - set(RATIO_LABELS)
    if unknown:
        raise ValueError(f"Unknown ratio channels: {', '.join(sorted(unknown))}.")
    return edits, params, files


def config_mismatches(ws: Workspace, records: list[dict]) -> list[str]:
    """Files of a loaded configuration whose uploaded bytes differ from the saved hash."""
    out = []
    for f in records:
        p = ws.uploads / str(f["set"]) / str(f["file"])
        want = f.get("sha256")
        if want and p.exists() and (ws.hashes.get(p) or sha256(p)) != want:
            out.append(f"{f['set']} / {f['file']}")
    return out


# ─── Unknowns ────────────────────────────────────────────────────────────────


def predict_unknowns(
    ws: Workspace,
    blank: Path,
    unknowns: list[Path],
    roi: tuple[int, int, int, int] | None,
    fit: pd.DataFrame,
    calib_format: str | None = None,
    dark: Path | None = None,
    clip_black: bool = True,
) -> pd.DataFrame:
    """Absorbance of unknown samples against their own blank, inverted through the fit.

    Absorbances come from core.calibration.process_set, the same function the
    calibration used, so derived channels (GmB, BdivG) are treated identically.
    Every unknown is staged as '1uM_<stem>': process_set needs a parseable
    concentration, and rows are matched back by filename, never by that value.
    With calib_format, any file in another format raises ValueError. A dark
    frame, if given, is subtracted as in the calibration.

    conc_sd_um is the standard inverse-prediction SD (fitting.predict_sd: one
    reading, slope and intercept uncertainty, distance from the centroid).
    Flags: above the fitted range, below the lowest fitted standard
    (extrapolation), below LOD, below LOQ; several can apply.
    """
    every = [blank, *unknowns, *([dark] if dark else [])]
    fmts = {p: file_format(p) for p in every}
    broken = [fmts[p][len(UNSUPPORTED) :] for p in every if fmts[p].startswith(UNSUPPORTED)]
    if broken:
        raise ValueError("These files cannot be used: " + " ".join(broken))
    if calib_format is not None:
        wrong = [f"{p.name} ({fmts[p]})" for p in every if fmts[p] != calib_format]
        if wrong:
            raise ValueError(
                f"The calibration was made from {calib_format} images; these are not: "
                + ", ".join(wrong)
                + ". Photograph blank and unknowns in the same format as the standards."
            )
    d = ws.root / "unknowns_staged"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    _link(d / f"blank_{blank.stem}{blank.suffix}", blank)
    if dark is not None:
        _link(d / f"dark_{dark.stem}{dark.suffix}", dark)
    back: dict[str, str] = {}
    for i, u in enumerate(unknowns):
        new = f"1uM_{i:03d}_{u.stem}{u.suffix}"
        _link(d / new, u)
        back[new] = u.name
    rows = add_ratio_rows(
        calibration.process_set(d, roi, clip_black=clip_black), list(RATIO_LABELS)
    )
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    warnings = quality_warnings(df.assign(set="unknowns"), back)
    df["filename"] = df["filename"].map(back)
    df = df.merge(fit, on="channel", how="inner")
    df["conc_um"] = (df["absorbance"] - df["intercept"]) / df["slope"]
    df["conc_sd_um"] = [
        float(predict_sd(r.absorbance, 1, r.slope, r.s_yx, int(r.n_fit_points), r.y_mean,
                         r.ss_xx, bool(r.force_zero)))
        for r in df.itertuples()
    ]  # fmt: skip
    checks = [
        (df["conc_um"] > df["max_fit_conc"], "above linear range"),
        (df["conc_um"] < df["min_fit_conc"], "below lowest standard"),
        (df["conc_um"] < df["lod"], "below LOD"),
        (df["conc_um"] < df["loq"], "below LOQ"),
    ]
    df["flag"] = [
        "; ".join(label for cond, label in checks if cond.iloc[i]) for i in range(len(df))
    ]
    # "below LOD" implies "below LOQ"; keep only the stronger one.
    df["flag"] = df["flag"].str.replace("below LOD; below LOQ", "below LOD", regex=False)
    out = df[["filename", "channel", "absorbance", "conc_um", "conc_sd_um", "flag", "lod", "loq"]]
    out.attrs["warnings"] = warnings
    return out


# ─── Display helpers ─────────────────────────────────────────────────────────


def preview(path: Path, max_side: int = 1400) -> tuple[Image.Image, float]:
    """Viewer-space RGB preview, downscaled; returns (image, viewer_px per preview_px)."""
    if images.is_raw(path):
        import rawpy

        with rawpy.imread(str(path)) as raw:
            # half_size: 4× faster demosaic, still ≥ 2000 px on phone sensors.
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, half_size=True)
        full_w, _ = images.probe_dims(path)
        img = Image.fromarray(rgb)
        scale = full_w / img.width
    else:
        codes, depth = images.read_rgb(path)
        if depth > 8:  # display only: keep the top 8 bits
            codes = (codes >> (depth - 8)).astype(np.uint8)
        img = Image.fromarray(codes)
        scale = 1.0
    if max(img.size) > max_side:
        f = max_side / max(img.size)
        img = img.resize((round(img.width * f), round(img.height * f)), Image.LANCZOS)
        scale /= f
    return img, scale


def draw_roi(
    img: Image.Image, roi: tuple[int, int, int, int] | None, scale: float, label: str = ""
) -> Image.Image:
    """Copy of a preview with the viewer-space ROI drawn on it."""
    out = img.copy()
    if roi is None:
        return out
    x, y, w, h = (v / scale for v in roi)
    d = ImageDraw.Draw(out)
    lw = max(2, round(max(out.size) / 300))
    # BCMaterials dark blue with an orange inner line: legible on pale and saturated
    # cuvette backgrounds alike.
    d.rectangle([x, y, x + w, y + h], outline=(13, 82, 160), width=lw)
    d.rectangle(
        [x + lw, y + lw, x + w - lw, y + h - lw], outline=(250, 186, 99), width=max(1, lw // 2)
    )
    if label:
        d.text((x + lw + 2, y + lw + 2), label, fill=(13, 82, 160))
    return out


def roi_crop(
    img: Image.Image,
    roi: tuple[int, int, int, int] | None,
    scale: float,
    size: tuple[int, int] = (120, 90),
) -> Image.Image:
    """The ROI of a preview (centre of the image without one), filled into `size`."""
    if roi is None:
        w, h = img.size
        box = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
    else:
        x, y, w, h = (v / scale for v in roi)
        box = (round(x), round(y), round(x + max(w, scale)), round(y + max(h, scale)))
    crop = img.crop(box)
    # Centre crop to the tile's aspect, so every tile shows colour edge to edge.
    tw, th = size
    cw, ch = crop.size
    if cw * th > ch * tw:
        nw = max(1, round(ch * tw / th))
        crop = crop.crop(((cw - nw) // 2, 0, (cw - nw) // 2 + nw, ch))
    else:
        nh = max(1, round(cw * th / tw))
        crop = crop.crop((0, (ch - nh) // 2, cw, (ch - nh) // 2 + nh))
    return crop.resize(size, Image.LANCZOS)


# ─── Kept runs (side-by-side comparison) ─────────────────────────────────────


def keep_run(ws: Workspace, calib: dict, label: str) -> dict:
    """Copy a calibration's results to runs/<n>/ and return its comparison record.

    run_calibration empties results/ every time, so a kept run needs its own copy.
    """
    runs = ws.root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    n = 1 + max((int(p.name) for p in runs.iterdir() if p.name.isdigit()), default=0)
    dest = runs / str(n)
    shutil.copytree(calib["dir"], dest)
    return {
        "id": n,
        "label": label.strip() or f"Run {n}",
        "dir": dest,
        "fit": pd.read_csv(dest / "fit_results.csv"),
        "calibration": pd.read_csv(dest / "calibration_table.csv"),
        "params": calib["params"],
        "format": calib["format"],
        "manifest_sha256": calib.get("manifest_sha256"),
        "data_key": calib.get("data_key"),
    }


COMPARE_COLUMNS = [
    "run", "format", "slope", "slope_ci95", "intercept", "r2", "lod", "loq", "lod_blank",
    "min_fit_conc", "max_fit_conc", "n_fit_points",
]  # fmt: skip


def compare_runs(runs: list[dict], channel: str) -> pd.DataFrame:
    """One row per kept run: the fit of `channel` (runs without it are left out)."""
    rows = []
    for r in runs:
        f = r["fit"][r["fit"]["channel"] == channel]
        if f.empty:
            continue
        rows.append({"run": r["label"], "format": r["format"], **f.iloc[0].to_dict()})
    df = pd.DataFrame(rows)
    return df.reindex(columns=COMPARE_COLUMNS) if not df.empty else df


def zip_dir(folder: Path) -> bytes:
    """Zip a folder into memory for st.download_button."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(folder))
    return buf.getvalue()
