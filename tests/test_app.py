"""test_app.py — the Streamlit app starts cleanly and shows every tab."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_starts_without_errors():
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [t.label for t in at.tabs]
    assert labels == ["1 Images", "2 ROI", "3 Calibration", "Unknowns", "Forward model",
                      "Compare", "About"]  # fmt: skip
    assert any("Tominaga" in m.value for m in at.markdown)
    # Empty states say what to do, not that something is wrong (REVIEW.md V8).
    assert any("No images yet" in i.value for i in at.info)
    assert not any("Workflow" in m.value for m in at.markdown)  # sidebar list removed (V3)


def test_calibration_runs_from_the_ui(tmp_path):
    """Two blanks and a dark frame per set, staged as if uploaded; then Run calibration."""
    from test_synthetic import _series, write_rgb

    from imagelab import engine

    ws = engine.Workspace(tmp_path / "ws")
    for i in (1, 2):
        src = tmp_path / f"src{i}"
        _series(src, [25, 50, 100, 200])
        write_rgb(src / "blank_1.tif", (0.61, 0.61, 0.61))
        write_rgb(src / "dark_0.tif", (0.001, 0.001, 0.001))
        for f in src.iterdir():
            ws.save_upload(f"set{i}", f.name, f.read_bytes())

    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["ws"] = ws
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    next(b for b in at.button if b.label == "Calibrate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.session_state["calib"]["dark"] is True
    labels = [m.label for m in at.metric]
    assert "R²" in labels and "LOD" in labels
    assert any("blank replicates" in c.value for c in at.caption)


def _two_sets(tmp_path):
    """Workspace with two synthetic 16-bit TIFF sets (blank + 4 standards each)."""
    from test_synthetic import _series

    from imagelab import engine

    ws = engine.Workspace(tmp_path / "ws")
    for i in (1, 2):
        src = tmp_path / f"src{i}"
        _series(src, [25, 50, 100, 200])
        for f in src.iterdir():
            ws.save_upload(f"set{i}", f.name, f.read_bytes())
    return ws


def _app(ws, **state):
    at = AppTest.from_file(str(APP), default_timeout=60)
    at.session_state["ws"] = ws
    for k, v in state.items():
        at.session_state[k] = v
    return at.run()


def test_removed_upload_leaves_the_analysis(tmp_path):
    """A file whose uploader entry is gone (✕) is deleted with its hash, id and edits."""
    ws = _two_sets(tmp_path)
    gone = ws.uploads / "set2" / "200uM_img.tif"
    at = _app(ws, saved_ids={(1, "fid-200"): gone},
              edits={("set2", gone.name): {"role": "exclude", "conc_um": 200.0}})  # fmt: skip
    assert not at.exception, [e.value for e in at.exception]
    assert not gone.exists() and gone not in ws.hashes
    assert at.session_state["saved_ids"] == {} and at.session_state["edits"] == {}
    assert (ws.uploads / "set1" / "200uM_img.tif").exists()  # not from an uploader: kept


def test_calibration_shows_the_settings_it_was_run_with(tmp_path):
    """Finding 21: changed settings do not relabel old results; they are flagged stale."""
    at = _app(_two_sets(tmp_path), cal_force_zero=True)
    at.button(key="FormSubmitter:calib_form-Calibrate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert "R² (uncentred)" in [m.label for m in at.metric]
    assert not any("out of date" in w.value for w in at.warning)

    at.session_state["cal_force_zero"] = False  # as after a submit that could not run
    at.run()
    assert "R² (uncentred)" in [m.label for m in at.metric]
    stale = [w.value for w in at.warning if "out of date" in w.value]
    assert stale and "force through origin: True → False" in stale[0]


def test_channel_options_follow_the_format(tmp_path):
    at = _app(_two_sets(tmp_path))
    main = at.selectbox(key="cal_main").options
    assert "G" in main and "G1" not in main and "B/G" in main
    roi_ch = next(s for s in at.selectbox if s.label == "Channel").options
    assert roi_ch == ["R", "G", "B"]


def test_damaged_file_is_flagged_not_a_traceback(tmp_path):
    from test_synthetic import _truncated_jpeg

    ws = _two_sets(tmp_path)
    bad = _truncated_jpeg(tmp_path / "000_bad.jpg")
    ws.save_upload("set1", "100uM_bad.tif", bad.read_bytes())  # sorts first among samples
    at = _app(ws)
    assert not at.exception, [e.value for e in at.exception]
    errs = [e.value for e in at.error]
    assert any("100uM_bad.tif: the file is damaged or incomplete" in e for e in errs)
    pick = next(s for s in at.selectbox if s.label == "Image")
    pick.set_value("set1 / 100uM_bad.tif").run()
    assert not at.exception, [e.value for e in at.exception]
    next(b for b in at.button if b.label == "Find ROI").click().run()
    assert not at.exception, [e.value for e in at.exception]


def test_bulk_role_action(tmp_path):
    at = _app(_two_sets(tmp_path))
    at.multiselect(key="bulk_files").set_value(["set1 / 25uM_img.tif", "set2 / 25uM_img.tif"])
    at.selectbox(key="bulk_role").set_value("exclude").run()  # Apply is enabled once picked
    next(b for b in at.button if b.label == "Apply").click().run()
    assert not at.exception, [e.value for e in at.exception]
    edits = at.session_state["edits"]
    assert edits[("set1", "25uM_img.tif")]["role"] == "exclude"
    assert edits[("set2", "25uM_img.tif")] == {"role": "exclude", "conc_um": 25.0}


def test_exports_and_comparison(tmp_path):
    """After a calibration: three downloads, and kept runs appear side by side."""
    at = _app(_two_sets(tmp_path))
    at.button(key="FormSubmitter:calib_form-Calibrate").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("Kept for comparison" not in m.value for m in at.markdown)
    at.text_input(key="keep_label").set_value("free intercept")
    at.button(key="FormSubmitter:keep_form-Keep for comparison").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert [r["label"] for r in at.session_state["runs"]] == ["free intercept"]

    at.session_state["cal_force_zero"] = True
    at.run()
    at.button(key="FormSubmitter:calib_form-Calibrate").click().run()
    at.button(key="FormSubmitter:keep_form-Keep for comparison").click().run()
    assert not at.exception, [e.value for e in at.exception]
    runs = at.session_state["runs"]
    assert len(runs) == 2 and runs[1]["label"] == "Run 2"
    assert runs[0]["dir"] != runs[1]["dir"] and all(r["dir"].exists() for r in runs)
    assert at.multiselect(key="cmp_runs").value == ["free intercept", "Run 2"]
    table = next(d for d in at.dataframe if "run" in d.value.columns).value
    assert list(table["run"]) == ["free intercept", "Run 2"]
    assert any("Kept for comparison:** 2" in m.value for m in at.markdown)
