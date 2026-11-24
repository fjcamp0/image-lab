"""
test_synthetic.py — calculations against synthetic images of known value.

Unlike test_parity.py, these need no external data and check physical truth
rather than agreement with the reference pipeline: reading at 8 and 16 bits,
clipping, ROI bounds, the automatic linear range, t values, ratio channels,
format checks and an end-to-end calibration with a known slope.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from PIL import Image

from imagelab import engine, roi
from imagelab.core import fitting, images

# ─── Helpers ─────────────────────────────────────────────────────────────────


def srgb_encode(lin: np.ndarray) -> np.ndarray:
    """Inverse of images.srgb_to_linear (IEC 61966-2-1), values in [0, 1]."""
    lin = np.clip(lin, 0, 1)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)


def write_rgb(path: Path, lin_rgb: tuple[float, float, float], size=(60, 40), bits=16) -> Path:
    """Uniform image whose linear RGB is lin_rgb, sRGB-encoded at 8 or 16 bits."""
    w, h = size
    enc = srgb_encode(np.asarray(lin_rgb, dtype=float))
    if bits == 16:
        arr = np.broadcast_to(np.round(enc * 65535).astype(np.uint16), (h, w, 3))
        tifffile.imwrite(path, np.ascontiguousarray(arr), photometric="rgb")
    else:
        arr = np.broadcast_to(np.round(enc * 255).astype(np.uint8), (h, w, 3))
        Image.fromarray(np.ascontiguousarray(arr)).save(path)
    return path


# ─── t values ────────────────────────────────────────────────────────────────


def test_t95_exact_and_conservative():
    assert fitting.t95(11) == pytest.approx(2.201)
    assert fitting.t95(10) == pytest.approx(2.228)
    # Between tabulated values: the lower dof, i.e. the larger (wider) t.
    assert fitting.t95(35) == pytest.approx(2.042)  # true 2.030
    assert fitting.t95(500) == pytest.approx(1.980)  # true 1.965
    assert np.isnan(fitting.t95(0))


# ─── Automatic linear range (REVIEW.md finding 1) ────────────────────────────

CONCS = np.array([7.8125, 15.625, 31.25, 62.5, 125, 250, 500, 1000])


def test_auto_range_keeps_every_point_of_a_line():
    y = 2e-4 * CONCS + 0.001
    assert fitting.auto_fit_mask(CONCS, y, None).all()


def test_auto_range_keeps_full_set_of_noisy_lines():
    """With linear data the full set must survive about 95 % of the time (test at 95 %)."""
    rng = np.random.default_rng(0)
    kept = [
        fitting.auto_fit_mask(CONCS, 2e-4 * CONCS + rng.normal(0, 0.003, CONCS.size), None).all()
        for _ in range(400)
    ]
    assert np.mean(kept) > 0.9


def test_auto_range_drops_saturating_top():
    """A response that bends over at high concentration loses its top points, not all.

    Significance is relative to the scatter: without noise any curvature counts,
    so the check uses a realistic noise level (SD 0.002 in A).
    """
    y = 0.2 * (1 - np.exp(-CONCS / 500))  # nearly linear below ~250 µM, curved above
    rng = np.random.default_rng(0)
    kept = np.array(
        [
            fitting.auto_fit_mask(CONCS, y + rng.normal(0, 0.002, CONCS.size), None).sum()
            for _ in range(400)
        ]
    )
    assert kept.max() <= 6  # 500 and 1000 µM always dropped
    assert np.mean(kept >= 5) > 0.95  # the near-linear part kept


def test_auto_range_never_below_three_points():
    y = np.log(CONCS)  # curved everywhere
    assert fitting.auto_fit_mask(CONCS, y, None).sum() >= 3


def test_explicit_range_is_a_threshold():
    y = 2e-4 * CONCS
    assert fitting.auto_fit_mask(CONCS, y, 250).tolist() == (CONCS <= 250).tolist()


# ─── Reading (findings 2 and 3) ──────────────────────────────────────────────


def test_8bit_code_128_linearises_per_iec(tmp_path):
    p = tmp_path / "g.png"
    Image.fromarray(np.full((10, 10, 3), 128, np.uint8)).save(p)
    assert images.read_srgb_means(p)["G"] == pytest.approx(0.215861, abs=1e-6)


def test_16bit_tiff_read_at_full_depth(tmp_path):
    p = tmp_path / "rgb16.tif"
    tifffile.imwrite(p, np.full((10, 10, 3), 30000, np.uint16), photometric="rgb")
    expected = float(images.srgb_to_linear(np.array(30000 / 65535)))
    m = images.read_srgb_means(p)
    assert m["R"] == pytest.approx(expected, rel=1e-9)
    assert images.describe_format(p) == "TIFF 16-bit"


def test_16bit_png_and_greyscale_are_rejected(tmp_path):
    grey = tmp_path / "grey16.png"
    Image.fromarray(np.full((10, 10), 30000, np.uint16)).save(grey)
    pal = tmp_path / "pal.png"
    Image.fromarray(np.full((10, 10, 3), 90, np.uint8)).convert("P").save(pal)
    for p in (grey, pal):
        with pytest.raises(images.UnsupportedImage):
            images.read_srgb_means(p)
        assert engine.file_format(p).startswith(engine.UNSUPPORTED)


def test_16bit_rgb_png_is_rejected_not_truncated(tmp_path):
    import struct
    import zlib

    w = h = 4
    raw = b"".join(b"\x00" + np.full((w, 3), 30000, ">u2").tobytes() for _ in range(h))

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))

    p = tmp_path / "rgb16.png"
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    p.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )
    with pytest.raises(images.UnsupportedImage, match="16-bit PNG"):
        images.read_srgb_means(p)


def test_descriptors_and_saturation(tmp_path):
    arr = np.full((20, 50, 3), 100, np.uint8)
    arr[:2, :, 2] = 255  # 10 % of the B channel clipped
    p = tmp_path / "s.png"
    Image.fromarray(arr).save(p)
    st = images.read_channel_stats(p)
    assert st["B"]["n_px"] == 1000
    assert st["B"]["frac_saturated"] == pytest.approx(0.10)
    assert st["R"]["frac_saturated"] == 0
    assert st["R"]["sd"] == pytest.approx(0, abs=1e-12)
    assert st["R"]["median"] == pytest.approx(st["R"]["mean"])


# ─── ROI bounds (finding 4) ──────────────────────────────────────────────────


def test_roi_outside_image_raises(tmp_path):
    p = write_rgb(tmp_path / "a.tif", (0.5, 0.5, 0.5), size=(60, 40))
    with pytest.raises(ValueError, match="does not fit"):
        images.read_channel_means(p, (50, 0, 20, 10))  # 10 px past the right edge
    assert images.read_channel_means(p, (40, 30, 20, 10))  # touches the corner: fine
    assert engine.roi_errors({"a": (60, 40), "b": (100, 100)}, (50, 0, 20, 10)) == [
        engine.roi_errors({"a": (60, 40)}, (50, 0, 20, 10))[0]
    ]


# ─── Workspace, validation and formats (findings 4b, 5, 6) ───────────────────


def test_unknowns_are_not_a_calibration_set(tmp_path):
    ws = engine.Workspace(tmp_path)
    ws.save_upload("set1", "blank.png", b"x")
    paths = ws.save_unknowns([("u.png", b"y")])
    assert not paths[0].is_relative_to(ws.uploads)
    assert [d.name for d in ws.uploads.iterdir()] == ["set1"]


def _meta(fmt1: str, fmt2: str) -> pd.DataFrame:
    rows = []
    for s, fmt in (("set1", fmt1), ("set2", fmt2)):
        rows += [
            {"set": s, "file": "b.x", "role": "blank", "conc_um": None, "format": fmt},
            {"set": s, "file": "c1.x", "role": "sample", "conc_um": 10.0, "format": fmt},
            {"set": s, "file": "c2.x", "role": "sample", "conc_um": 20.0, "format": fmt},
            {"set": s, "file": "c3.x", "role": "sample", "conc_um": 40.0, "format": fmt},
        ]
    return pd.DataFrame(rows)


def test_formats_must_match_across_sets():
    errors, _ = engine.validate(_meta("RAW", "JPEG 8-bit"))
    assert any("mixes image formats" in e for e in errors)
    errors, _ = engine.validate(_meta("TIFF 16-bit", "TIFF 8-bit"))
    assert any("mixes image formats" in e for e in errors)
    errors, warnings = engine.validate(_meta("JPEG 8-bit", "JPEG 8-bit"))
    assert not errors and engine.JPEG_WARNING in warnings


def test_unreadable_file_is_an_error():
    meta = _meta("RAW", "RAW")
    meta.loc[1, "format"] = engine.UNSUPPORTED + "c1.x: greyscale image (L)."
    errors, _ = engine.validate(meta)
    assert any("greyscale" in e for e in errors)


# ─── Ratio channels ──────────────────────────────────────────────────────────


def test_ratio_channel_is_difference_of_absorbances():
    rows = [
        {"filename": "f", "set": "s", "concentration_um": 1.0, "channel": ch,
         "raw_mean": s, "blank_mean": b, "absorbance": -np.log10(s / b)}
        for ch, s, b in (("B", 0.2, 0.8), ("G", 0.5, 0.6), ("R", 0.7, 0.7))
    ]  # fmt: skip
    out = {r["channel"]: r["absorbance"] for r in engine.add_ratio_rows(rows, ["BdivG", "RdivB"])}
    assert out["BdivG"] == pytest.approx(out["B"] - out["G"], abs=1e-12)
    assert out["RdivB"] == pytest.approx(out["R"] - out["B"], abs=1e-12)


# ─── End to end ──────────────────────────────────────────────────────────────

EPS_L = {"R": 0.0, "G": 2e-4, "B": 1e-3}  # absorbance per µM, per channel
I0 = {"R": 0.6, "G": 0.6, "B": 0.6}  # linear blank intensity


def _series(folder: Path, concs, size=(60, 40)) -> None:
    """A blank plus one Beer-Lambert standard per concentration, 16-bit TIFF."""
    folder.mkdir(parents=True)
    write_rgb(folder / "blank_0.tif", tuple(I0[c] for c in "RGB"), size)
    for c in concs:
        lin = tuple(I0[ch] * 10 ** (-EPS_L[ch] * c) for ch in "RGB")
        write_rgb(folder / f"{c:g}uM_img.tif", lin, size)


def _meta_for(ws: engine.Workspace, folders: list[Path]) -> pd.DataFrame:
    rows = []
    for i, fd in enumerate(folders, 1):
        for f in sorted(fd.iterdir()):
            p = ws.save_upload(f"set{i}", f.name, f.read_bytes())
            role, conc = engine.guess_role(f.name)
            fmt = engine.file_format(p)
            rows.append({"set": f"set{i}", "file": f.name, "role": role, "conc_um": conc,
                         "format": fmt})  # fmt: skip
    return pd.DataFrame(rows)


def test_calibration_recovers_known_slope(tmp_path):
    concs = [25, 50, 100, 200, 400]
    folders = [tmp_path / "src1", tmp_path / "src2"]
    for fd in folders:
        _series(fd, concs)
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, folders)
    errors, _ = engine.validate(meta)
    assert not errors, errors
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, (10, 10, 20, 10), False, None, name_map=name_map)
    assert run["ok"], run["log"]
    assert run["format"] == "TIFF 16-bit" and run["warnings"] == []
    fit = pd.read_csv(run["dir"] / "fit_results.csv").set_index("channel")
    for ch in ("B", "G"):
        assert fit.loc[ch, "slope"] == pytest.approx(EPS_L[ch], rel=2e-3)
        assert fit.loc[ch, "n_fit_points"] == len(concs)  # linear data: nothing dropped
    assert fit.loc["BdivG", "slope"] == pytest.approx(EPS_L["B"] - EPS_L["G"], rel=2e-3)
    table = pd.read_csv(run["dir"] / "absorbance_table.csv")
    assert {"n_px", "raw_sd", "raw_median", "frac_saturated", "frac_dark"} <= set(table)

    # Unknowns: same format quantified, another format refused.
    uk = tmp_path / "uk"
    _series(uk, [150])
    fit_df = engine.load_results(run["dir"], name_map)["fit"]
    pred = engine.predict_unknowns(
        ws, uk / "blank_0.tif", [uk / "150uM_img.tif"], (10, 10, 20, 10), fit_df, run["format"]
    )
    b = pred[pred["channel"] == "B"].iloc[0]
    assert b["conc_um"] == pytest.approx(150, rel=5e-3) and b["flag"] == ""
    jpg = write_rgb(tmp_path / "u.png", (0.3, 0.3, 0.3), bits=8)
    with pytest.raises(ValueError, match="same format"):
        engine.predict_unknowns(ws, jpg, [jpg], None, fit_df, run["format"])


def test_set_with_smaller_images_fails_loudly(tmp_path):
    """Finding 4: an ROI outside one set's images must stop the run, not drop the set."""
    _series(tmp_path / "src1", [25, 50, 100], size=(60, 40))
    _series(tmp_path / "src2", [25, 50, 100], size=(30, 20))
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, [tmp_path / "src1", tmp_path / "src2"])
    set_dirs, _ = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, (10, 10, 40, 20), False, 1000.0)
    assert not run["ok"] and "does not fit" in run["log"]


def test_saturated_standard_is_reported(tmp_path):
    src = tmp_path / "src"
    _series(src, [25, 50, 100])
    write_rgb(src / "50uM_img.tif", (1.0, 1.0, 1.0))  # overexposed standard
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, [src])
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, None, False, 1000.0, name_map=name_map)
    assert run["ok"], run["log"]
    assert any("50uM_img.tif" in w and "saturated" in w for w in run["warnings"])


# ─── Automatic ROI (finding 7) ───────────────────────────────────────────────


def _plane_series(tmp_path: Path, dark_cols: int) -> tuple[Path, list[Path]]:
    """Blank plus samples with a black band on the left, 8-bit PNG."""
    rng = np.random.default_rng(1)
    paths = []
    for i, level in enumerate([200, 150, 110]):
        arr = np.clip(rng.normal(level, 3, (200, 400, 3)), 1, 254).astype(np.uint8)
        arr[:, :dark_cols] = 0
        p = tmp_path / f"{i}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths[0], paths[1:]


def test_auto_roi_avoids_blocks_without_signal(tmp_path):
    blank, samples = _plane_series(tmp_path, dark_cols=100)
    res = roi.select_roi(blank, samples, "B", block_px=50, win_h=2, win_w=2)
    assert res.roi[0] >= 100  # never on the black band
    assert np.isfinite(res.score)


def test_auto_roi_errors_when_no_clean_window(tmp_path):
    blank, samples = _plane_series(tmp_path, dark_cols=300)
    with pytest.raises(ValueError, match="no signal"):
        roi.select_roi(blank, samples, "B", block_px=50, win_h=2, win_w=4)


# ─── Phase 2: statistics (findings 8, 10, 11, 15, 16) ────────────────────────


def test_r2_through_origin_is_uncentred_and_not_negative():
    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([1.05, 0.98, 1.02, 1.0])  # flat: a line through 0 fits it badly
    slope, r2 = fitting.linfit_zero(x, y)
    expected = 1 - np.sum((y - slope * x) ** 2) / np.sum(y**2)
    assert r2 == pytest.approx(expected) and r2 > 0


def test_lod_uses_absolute_slope():
    x = np.array([10.0, 20, 40, 80])
    y = -1e-3 * x + np.array([0.001, -0.001, 0.0005, -0.0005])
    st = fitting.regression_stats(x, y)
    assert st["slope"] < 0
    assert st["lod"] == pytest.approx(3.3 * st["s_yx"] / abs(st["slope"]))
    assert st["loq"] > st["lod"] > 0


def test_inverse_prediction_sd_matches_formula_and_simulation():
    """Formula against a Monte Carlo of calibrate-then-predict with known noise."""
    x = np.array([10.0, 20, 40, 80, 160])
    b, a, s = 1e-3, 0.002, 0.004
    st = fitting.regression_stats(x, b * x + a)  # noise-free: only the geometry is used
    x0 = 150.0
    rng = np.random.default_rng(3)
    preds = []
    for _ in range(4000):
        f = fitting.regression_stats(x, b * x + a + rng.normal(0, s, x.size))
        y0 = b * x0 + a + rng.normal(0, s)
        preds.append((y0 - f["intercept"]) / f["slope"])
    # With the true σ the formula gives the scatter of the predictions. (With s_yx from
    # 3 dof it would on average be lower: s is a biased estimate of σ.)
    expected = fitting.predict_sd(b * x0 + a, 1, b, s, x.size, st["y_mean"], st["ss_xx"])
    assert float(expected) == pytest.approx(np.std(preds), rel=0.05)
    # And it is larger than the old s_yx/slope, increasingly so away from the centroid.
    old = s / b
    assert fitting.predict_sd(b * x0 + a, 1, b, s, 5, st["y_mean"], st["ss_xx"]) > 1.1 * old
    centre = fitting.predict_sd(st["y_mean"], 1, b, s, 5, st["y_mean"], st["ss_xx"])
    assert centre == pytest.approx(old * np.sqrt(1 + 1 / 5))


def test_blank_lod_pools_within_sets():
    blanks = {"set1": [0.001, -0.001], "set2": [0.0, 0.002, -0.002], "set3": [0.0]}
    out = fitting.blank_lod(blanks, -2e-3)
    s = np.sqrt((0.001**2 * 2 + 0.002**2 * 2) / (1 + 2))
    assert out["blank_dof"] == 3 and out["s_blank"] == pytest.approx(s)
    assert out["lod_blank"] == pytest.approx(3.3 * s / 2e-3)
    assert np.isnan(fitting.blank_lod({"set1": [0.0]}, 1e-3)["lod_blank"])


def test_calibration_table_averages_within_set_first():
    df = pd.DataFrame(
        {
            "set": ["s1", "s1", "s1", "s2", "s1"],
            "role": ["sample"] * 4 + ["blank"],
            "concentration_um": [10.0, 10.0, 10.0, 10.0, np.nan],
            "channel": ["B"] * 5,
            "absorbance": [0.10, 0.12, 0.14, 0.20, 0.003],
        }
    )
    t = engine.calibration.build_calibration_table(df).iloc[0]
    assert t["n_replicates"] == 2 and t["n_images"] == 4  # blank row ignored
    assert t["absorbance_mean"] == pytest.approx((0.12 + 0.20) / 2)
    assert t["absorbance_std"] == pytest.approx(np.std([0.12, 0.20], ddof=1))
    single = engine.calibration.build_calibration_table(df[df["set"] == "s2"]).iloc[0]
    assert np.isnan(single["absorbance_std"])  # n = 1: unknown, not perfect


# ─── Phase 2: blanks, dark frames, concentrations (findings 8, 13, 14) ──────


def test_several_blanks_are_averaged_and_give_a_blank_lod(tmp_path):
    src = tmp_path / "src"
    _series(src, [25, 50, 100, 200])
    write_rgb(src / "blank_1.tif", (0.62, 0.62, 0.62))  # a second, slightly brighter blank
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, [src])
    errors, _ = engine.validate(meta)
    assert not errors, errors
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, None, False, 1000.0, name_map=name_map)
    assert run["ok"], run["log"]
    table = pd.read_csv(run["dir"] / "absorbance_table.csv")
    b = table[(table["channel"] == "B") & (table["role"] == "sample")]
    ref = (0.6 + 0.62) / 2  # linear means of the two blanks, averaged
    assert b["blank_mean"].iloc[0] == pytest.approx(ref, rel=1e-4)
    blanks = table[(table["channel"] == "B") & (table["role"] == "blank")]["absorbance"]
    assert sorted(blanks) == pytest.approx(sorted(-np.log10([0.6 / ref, 0.62 / ref])), abs=1e-4)
    fit = pd.read_csv(run["dir"] / "fit_results.csv").set_index("channel")
    assert fit.loc["B", "blank_dof"] == 1 and np.isfinite(fit.loc["B", "lod_blank"])


def test_dark_frame_is_subtracted(tmp_path):
    """Sample and blank carry a +0.05 offset; the dark frame removes it."""
    src = tmp_path / "src"
    src.mkdir()
    off = 0.05
    write_rgb(src / "blank_0.tif", (0.6 + off,) * 3)
    for c in (25, 50, 100):
        write_rgb(src / f"{c}uM_img.tif", (0.6 * 10 ** (-1e-3 * c) + off,) * 3)
    write_rgb(src / "dark_0.tif", (off,) * 3)
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, [src])
    assert (meta["role"] == "dark").sum() == 1
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, None, True, 1000.0, name_map=name_map)
    assert run["ok"], run["log"]
    fit = pd.read_csv(run["dir"] / "fit_results.csv").set_index("channel")
    assert fit.loc["B", "slope"] == pytest.approx(1e-3, rel=2e-3)


def test_raw_clip_below_black_is_opt_in(monkeypatch, tmp_path):
    """A fake 2 × 2 RGGB sensor whose R pixels straddle the black level (64)."""
    import types

    import rawpy

    bayer = np.tile(np.array([[60, 600], [600, 600]], np.uint16), (2, 2))
    bayer[0, 2] = 68  # R values: 60, 68, 60, 60 → minus 64: −4, 4, −4, −4
    raw = types.SimpleNamespace(
        raw_image_visible=bayer,
        raw_colors_visible=np.tile(np.array([[0, 1], [3, 2]]), (2, 2)),
        sizes=types.SimpleNamespace(flip=0),
        white_level=1023,
        black_level_per_channel=[64] * 4,
        color_desc=b"RGBG",
    )
    monkeypatch.setattr(rawpy, "imread", lambda _p: _Ctx(raw))
    p = tmp_path / "x.dng"
    clipped = images.read_raw_stats(p)["R"]["mean"]
    kept = images.read_raw_stats(p, clip_black=False)["R"]["mean"]
    assert clipped == pytest.approx(1.0) and kept == pytest.approx(-2.0)


class _Ctx:
    """Context manager returning a fixed object (stands in for rawpy.imread)."""

    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        return self.obj

    def __exit__(self, *exc):
        return False


def test_close_concentrations_merge_only_when_same_standard():
    merges, close = engine.concentration_groups([7.8, 7.812, 7.8125, 100, 105, 200])
    assert {c for c, _ in merges} == {7.812, 7.8125} and all(g == 7.8 for _, g in merges)
    assert close == [(100, 105)]
    meta = _meta("RAW", "RAW")
    meta.loc[meta["conc_um"] == 20.0, "conc_um"] = [20.0, 21.0]
    _, warnings = engine.validate(meta)
    assert any("kept as two standards" in w for w in warnings)


def test_close_concentrations_stay_apart_in_the_fit(tmp_path):
    src = tmp_path / "src"
    _series(src, [25, 100, 105, 200])
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, [src])
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, None, False, 1000.0, name_map=name_map)
    cal = pd.read_csv(run["dir"] / "calibration_table.csv")
    assert {100.0, 105.0} <= set(cal["concentration_um"])


# ─── Phase 2: unknowns, orientation, provenance (findings 11, 17, 18, 19) ───


def test_unknown_below_lowest_standard_is_flagged(tmp_path):
    concs = [50, 100, 200, 400]
    folders = [tmp_path / "s1", tmp_path / "s2"]
    for fd in folders:
        _series(fd, concs)
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, folders)
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, None, False, 1000.0, name_map=name_map)
    fit_df = engine.load_results(run["dir"], name_map)["fit"]
    uk = tmp_path / "uk"
    _series(uk, [20, 150])
    pred = engine.predict_unknowns(
        ws, uk / "blank_0.tif", [uk / "20uM_img.tif", uk / "150uM_img.tif"], None, fit_df
    )
    b = pred[pred["channel"] == "B"].set_index("filename")
    assert "below lowest standard" in b.loc["20uM_img.tif", "flag"]
    assert b.loc["150uM_img.tif", "flag"] == ""
    assert (b["conc_sd_um"] > 0).all()


@pytest.mark.parametrize("orientation", range(1, 9))
def test_exif_orientation_matches_pillow(tmp_path, orientation):
    from PIL import ImageOps

    rng = np.random.default_rng(orientation)
    arr = rng.integers(0, 255, (6, 10, 3), dtype=np.uint8)
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[0x0112] = orientation
    p = tmp_path / "o.png"
    im.save(p, exif=exif)
    got, _ = images.read_rgb(p)
    with Image.open(p) as ref_im:
        ref = np.array(ImageOps.exif_transpose(ref_im).convert("RGB"))
    assert np.array_equal(got, ref)
    assert images.probe_dims(p) == (ref.shape[1], ref.shape[0])


def test_same_size_replacement_is_written(tmp_path):
    ws = engine.Workspace(tmp_path)
    p = ws.save_upload("set1", "a.dng", b"AAAA")
    ws.save_upload("set1", "a.dng", b"BBBB")  # same name, same size, other content
    assert p.read_bytes() == b"BBBB"


def test_provenance_header_round_trips():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    txt = engine.provenance_csv(df, {"export": "test", "files": [{"file": "f", "sha256": "0"}]})
    assert txt.startswith("# tool: image-lab")
    assert "numpy:" in txt and "export: test" in txt
    back = pd.read_csv(__import__("io").StringIO(txt), comment="#")
    pd.testing.assert_frame_equal(back, df)


# ─── Phase 3: uploads, damaged files, channels, configurations ───────────────


class _Up:
    """Stand-in for Streamlit's UploadedFile: file_id, name, getvalue()."""

    def __init__(self, file_id: str, name: str, data: bytes):
        self.file_id, self.name, self._data = file_id, name, data

    def getvalue(self) -> bytes:
        return self._data


def test_sync_uploads_mirrors_the_uploaders(tmp_path):
    ws = engine.Workspace(tmp_path)
    kept = ws.save_upload("set1", "preloaded.tif", b"P")  # not from an uploader: never deleted
    saved: dict = {}
    a, b, c = _Up("a", "a.tif", b"A"), _Up("b", "b.tif", b"B"), _Up("c", "c.tif", b"C")
    assert engine.sync_uploads(ws, saved, {0: [a, b], 1: [c]}) == []
    pa, pc = ws.uploads / "set1" / "a.tif", ws.uploads / "set2" / "c.tif"
    assert pa.exists() and pc.exists() and pa in ws.hashes

    removed = engine.sync_uploads(ws, saved, {0: [b], 1: [c]})  # ✕ on a.tif
    assert removed == [pa] and not pa.exists() and pa not in ws.hashes
    assert set(saved) == {(0, "b"), (1, "c")}

    removed = engine.sync_uploads(ws, saved, {0: [b]})  # number of sets reduced to 1
    assert removed == [pc] and not (ws.uploads / "set2").exists()
    assert kept.exists()


def test_sync_uploads_same_name_keeps_the_remaining_upload(tmp_path):
    ws = engine.Workspace(tmp_path)
    saved: dict = {}
    old, new = _Up("1", "x.tif", b"OLD"), _Up("2", "x.tif", b"NEW")
    engine.sync_uploads(ws, saved, {0: [old, new]})
    p = ws.uploads / "set1" / "x.tif"
    assert p.read_bytes() == b"NEW"
    assert engine.sync_uploads(ws, saved, {0: [old]}) == []  # the newer copy removed
    assert p.read_bytes() == b"OLD"


def _truncated_jpeg(path: Path) -> Path:
    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (200, 300, 3), dtype=np.uint8)).save(path, quality=95)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    return path


def test_truncated_and_garbage_files_are_reported(tmp_path):
    jpg = _truncated_jpeg(tmp_path / "half.jpg")
    assert images.describe_format(jpg) == "JPEG 8-bit"  # the header alone looks fine
    fmt = engine.file_format(jpg)
    assert fmt.startswith(engine.UNSUPPORTED) and "damaged or incomplete" in fmt
    junk = tmp_path / "junk.dng"
    junk.write_bytes(b"not a raw file" * 100)
    fmt = engine.file_format(junk)
    assert fmt.startswith(engine.UNSUPPORTED) and "junk.dng" in fmt
    png = tmp_path / "junk.png"
    png.write_bytes(b"garbage")
    assert "not an image file" in engine.file_format(png)
    assert str(tmp_path) not in engine.file_format(png)  # plain words, no server paths


def test_damaged_unknown_is_a_clear_error(tmp_path):
    ws = engine.Workspace(tmp_path / "ws")
    blank = write_rgb(tmp_path / "blank.tif", (0.6, 0.6, 0.6))
    bad = _truncated_jpeg(tmp_path / "u.jpg")
    with pytest.raises(ValueError, match="cannot be used: u.jpg: the file is damaged"):
        engine.predict_unknowns(ws, blank, [bad], None, pd.DataFrame(), "TIFF 16-bit")


def test_channels_follow_the_loaded_format():
    assert engine.format_channels("RAW") == ["R", "G1", "G2", "B"]
    assert engine.format_channels("JPEG 8-bit") == ["R", "G", "B"]
    meta = _meta("TIFF 8-bit", "TIFF 8-bit")
    assert engine.calibration_format(meta) == "TIFF 8-bit"
    meta.loc[0, "role"] = "exclude"
    meta.loc[0, "format"] = "RAW"  # excluded files do not count
    assert engine.calibration_format(meta) == "TIFF 8-bit"
    assert engine.calibration_format(_meta("RAW", "JPEG 8-bit")) is None


def test_configuration_round_trips(tmp_path):
    ws = engine.Workspace(tmp_path)
    ws.save_upload("set1", "b.x", b"blank")
    ws.save_upload("set1", "c1.x", b"std")
    meta = _meta("RAW", "RAW")
    meta.loc[2, "role"] = "exclude"
    params = {"roi_viewer_xywh": [1, 2, 30, 40], "roi_source": "drawn by hand",
              "force_zero": True, "max_fit_conc_um": 20.0, "highlight_channel": "BdivG",
              "ratio_channels": ["BdivG"], "raw_clip_below_black": False}  # fmt: skip
    text = engine.config_yaml(ws, meta, params)
    edits, back, records = engine.parse_config(text)
    assert back == params
    assert edits[("set1", "c2.x")] == {"role": "exclude", "conc_um": 20.0}
    assert edits[("set2", "b.x")] == {"role": "blank", "conc_um": None}
    assert len(records) == len(meta)
    assert engine.config_mismatches(ws, records) == []
    ws.save_upload("set1", "c1.x", b"another image, same name")
    assert engine.config_mismatches(ws, records) == ["set1 / c1.x"]


def test_manifest_loads_as_configuration(tmp_path):
    ws = engine.Workspace(tmp_path)
    ws.save_upload("set1", "b.x", b"blank")
    meta = _meta("RAW", "RAW").iloc[:1].assign(format="unsupported: x")
    ws.results.mkdir(parents=True)
    path = engine.write_manifest(ws, meta, {}, {"force_zero": False, "max_fit_conc_um": None,
                                                "roi_viewer_xywh": None, "dark_frames": 0})  # fmt: skip
    edits, params, _ = engine.parse_config(path.read_text("utf-8"))
    assert edits == {("set1", "b.x"): {"role": "blank", "conc_um": None}}
    assert params["max_fit_conc_um"] is None and params["force_zero"] is False


@pytest.mark.parametrize(
    "text, why",
    [
        ("just: text", "no 'files' list"),
        ("files: [{set: s, file: f, role: standard}]", "unknown role"),
        ("files: []\nparameters: {roi_viewer_xywh: [1, 2, 3]}", "four integers"),
        ("files: []\nparameters: {ratio_channels: [XdivY]}", "Unknown ratio"),
        ("files: [", "valid YAML"),
    ],
)
def test_bad_configuration_is_rejected(text, why):
    with pytest.raises(ValueError, match=why):
        engine.parse_config(text)


# ─── Phase 4: exports, kept runs, theme ──────────────────────────────────────


def _calibrate(tmp_path):
    folders = [tmp_path / "src1", tmp_path / "src2"]
    for fd in folders:
        if not fd.exists():
            _series(fd, [25, 50, 100, 200])
    ws = engine.Workspace(tmp_path / "ws")
    meta = _meta_for(ws, folders)
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, None, False, None, name_map=name_map,
                                 ratios=["RdivG"])  # fmt: skip
    assert run["ok"], run["log"]
    return ws, meta, name_map, run


def test_excel_and_html_exports_carry_provenance(tmp_path):
    import openpyxl

    from imagelab import report

    ws, meta, name_map, run = _calibrate(tmp_path)
    params = {"roi_viewer_xywh": None, "force_zero": False, "image_format": run["format"],
              "linear_range_rule": run["fit_rule"]}  # fmt: skip
    mpath = engine.write_manifest(ws, meta, name_map, params, run["warnings"])
    sha = engine.sha256(mpath)
    unk = pd.DataFrame({"filename": ["u.tif"], "channel": ["B"], "conc_um": [42.0]})
    xl = report.excel_bytes(run["dir"], sha, unk, {"unknowns_files": [{"file": "u.tif"}]})
    import io

    book = openpyxl.load_workbook(io.BytesIO(xl))
    assert book.sheetnames[:3] == ["provenance", "parameters", "files"]
    assert {"fit", "calibration", "absorbance", "residuals", "unknowns"} <= set(book.sheetnames)
    prov = {r[0]: r[1] for r in book["provenance"].iter_rows(min_row=2, values_only=True)}
    assert prov["calibration_manifest_sha256"] == sha and prov["tool"] == "image-lab"
    files = list(book["files"].iter_rows(min_row=2, values_only=True))
    assert len(files) == len(meta)
    names = {r[0] for r in book["absorbance"].iter_rows(min_row=2, values_only=True)}
    assert names == {"25uM_img.tif", "50uM_img.tif", "100uM_img.tif", "200uM_img.tif"}

    page = report.html_report(run["dir"], sha, "B", unk, None, None, {"note": "x"})
    assert "<h1>Calibration report</h1>" in page and sha in page
    assert page.count("data:image/png;base64,") >= 3  # figures inlined
    assert "src='http" not in page and 'src="http' not in page  # nothing fetched
    assert "Unknown samples" in page


def test_kept_runs_survive_a_new_calibration(tmp_path):
    ws, _meta, _n, run = _calibrate(tmp_path)
    kept = engine.keep_run(ws, {**run, "params": {"a": 1}, "manifest_sha256": "x"}, "")
    assert kept["label"] == "Run 1" and (kept["dir"] / "fit_results.csv").exists()
    _calibrate(tmp_path)  # empties results/
    assert (kept["dir"] / "fit_results.csv").exists()
    second = engine.keep_run(ws, {**run, "params": {}, "manifest_sha256": "y"}, "LED")
    table = engine.compare_runs([kept, second], "B")
    assert list(table["run"]) == ["Run 1", "LED"]
    assert table["slope"].iloc[0] == pytest.approx(EPS_L["B"], rel=2e-3)
    assert engine.compare_runs([kept], "nope").empty


def test_theme_styles_charts_and_figures():
    import altair as alt
    import matplotlib.pyplot as plt

    from imagelab import theme

    spec = theme.brand_chart(alt.Chart(pd.DataFrame({"x": [1]})).mark_point()).to_dict()
    assert spec["config"]["font"] == theme.FONT_BODY
    with theme.mpl_style():
        assert plt.rcParams["font.family"][0] == theme.FONT_BODY
    for ch in ("R", "G", "B", "G1", "G2"):  # physical channel colours are not rebranded
        assert theme.CHANNEL_COLORS[ch] == {"R": "#e74c3c", "G": "#27ae60", "G1": "#2ecc71",
                                            "G2": "#1abc9c", "B": "#2980b9"}[ch]  # fmt: skip
    assert theme.ORANGE not in theme.CHANNEL_COLORS.values()  # orange is the ROI's alone


def test_roi_crop_fills_the_tile():
    img = Image.new("RGB", (400, 200), (10, 20, 30))
    img.paste((200, 100, 50), (100, 50, 300, 150))
    tile = engine.roi_crop(img, (200, 100, 400, 200), 2.0)  # viewer px at scale 2
    assert tile.size == (120, 90)
    assert tile.getpixel((60, 45)) == (200, 100, 50)
    assert engine.roi_crop(img, None, 1.0).size == (120, 90)
