"""
test_parity.py — image-lab must reproduce the reference pipeline exactly.

Runs the app engine on real acquisition sets and compares absorbances, fits
and the automatic ROI against the reference CLI (raw-image-analysis), which
produced the figures of the publication.

Needs two environment variables, otherwise skipped:
    IMAGELAB_TEST_SETS  folders of one acquisition set each, separated by os.pathsep
    IMAGELAB_RIA_DIR    a raw-image-analysis checkout with its own .venv
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pandas as pd
import pytest
import yaml

from imagelab import engine, roi

SETS = [Path(p) for p in os.environ.get("IMAGELAB_TEST_SETS", "").split(os.pathsep) if p]
RIA = Path(os.environ.get("IMAGELAB_RIA_DIR", "/nonexistent"))
RIA_PY = RIA / ".venv" / "bin" / "python"

pytestmark = pytest.mark.skipif(
    not SETS or not RIA_PY.exists(), reason="reference data or reference pipeline not available"
)

ROI = (200, 700, 680, 520)
# Explicit linear range, as in every calibration of the publication (run_config.yaml).
# image-lab replaced the reference's automatic range rule (REVIEW.md, finding 1), so
# fits are compared only where both programs apply the same rule.
MAX_FIT_CONC = 4000.0


def _meta_from_folders(ws: engine.Workspace) -> pd.DataFrame:
    """Upload every image of each reference set, roles guessed from filenames."""
    rows = []
    for i, sd in enumerate(SETS, 1):
        for f in engine.images.list_images(sd):
            ws.save_upload(f"set{i}", f.name, f.read_bytes())
            role, conc = engine.guess_role(f.name)
            rows.append({"set": f"set{i}", "file": f.name, "role": role, "conc_um": conc})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def reference(tmp_path_factory) -> Path:
    """Run the reference calibrate.py once."""
    proj = tmp_path_factory.mktemp("ref")
    cmd = [RIA_PY, RIA / "s02_calibrate" / "calibrate.py", "--project", proj, "--free-intercept"]
    cmd += ["--max-fit-conc", MAX_FIT_CONC]
    for sd in SETS:  # typer list options are repeated, not space-separated
        cmd += ["--sets", sd]
    for v in ROI:
        cmd += ["--roi", v]
    subprocess.run(list(map(str, cmd)), check=True, capture_output=True, cwd=RIA)
    return proj / "image_analysis" / "s02_calibrate"


@pytest.fixture(scope="module")
def app_run(tmp_path_factory) -> tuple[dict, dict]:
    """Run the engine the way the UI does."""
    ws = engine.Workspace(tmp_path_factory.mktemp("app"))
    meta = _meta_from_folders(ws)
    errors, _ = engine.validate(meta)
    assert not errors, errors
    set_dirs, name_map = engine.stage_sets(ws, meta)
    run = engine.run_calibration(ws, set_dirs, ROI, force_zero=False, max_fit_conc=MAX_FIT_CONC)
    assert run["ok"], run["log"]
    return run, name_map


def test_absorbances_match(reference, app_run):
    run, name_map = app_run
    ref = pd.read_csv(reference / "absorbance_table.csv")
    got = engine.load_results(run["dir"], name_map)["absorbance"]
    key = ["concentration_um", "channel", "set_idx"]
    for df in (ref, got):
        df["set_idx"] = df.groupby(["concentration_um", "channel"]).cumcount()
    m = ref.merge(got, on=key, suffixes=("_ref", "_app"))
    assert len(m) == len(ref) == len(got)
    pd.testing.assert_series_equal(
        m["absorbance_ref"], m["absorbance_app"], check_names=False, atol=1e-6, rtol=0
    )


def test_fits_match(reference, app_run):
    run, _ = app_run
    ref = pd.read_csv(reference / "fit_results.csv").set_index("channel").sort_index()
    got = pd.read_csv(run["dir"] / "fit_results.csv").set_index("channel").sort_index()
    cols = ["slope", "intercept", "r2", "lod", "loq", "max_fit_conc", "n_fit_points"]
    pd.testing.assert_frame_equal(ref[cols], got[cols], rtol=1e-5)


def test_auto_roi_matches(tmp_path):
    sd = SETS[0]
    files = engine.images.list_images(sd)
    blank = next(f for f in files if engine.naming.is_blank(f.stem))
    samples = [f for f in files if f != blank]
    out = tmp_path / "roi"
    cmd = [RIA_PY, RIA / "scripts" / "roi_selector.py", "--img-dir", sd, "--blank", blank.name]
    cmd += ["--out-dir", out, "--channel", "B", "--block", 100, "--win-h", 4, "--win-w", 8]
    subprocess.run(list(map(str, cmd)), check=True, capture_output=True, cwd=RIA)
    r = yaml.safe_load((out / "rois.yaml").read_text())["rois"][0]
    got = roi.select_roi(blank, samples, "B", 100, 4, 8)
    assert got.roi == (r["x"], r["y"], r["w"], r["h"])


def test_generic_ratio_reproduces_core_bdivg():
    """add_ratio_rows' A_P − A_R formula gives the core pipeline's B/G exactly."""
    rows = engine.calibration.process_set(SETS[0], ROI)
    core = {r["filename"]: r["absorbance"] for r in rows if r["channel"] == "BdivG"}
    stripped = [r for r in rows if r["channel"] != "BdivG"]
    ours = {
        r["filename"]: r["absorbance"]
        for r in engine.add_ratio_rows(stripped, ["BdivG"])
        if r["channel"] == "BdivG"
    }
    assert core.keys() == ours.keys()
    for f, a_core in core.items():
        assert abs(a_core - ours[f]) < 1e-12, f
