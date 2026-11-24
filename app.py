"""
app.py — image-lab Streamlit interface.

Camera colorimetry end to end: upload images of a concentration series
(RAW or JPEG/PNG/TIFF), mark the blanks, choose the measurement ROI
automatically or by hand, compute absorbance and Beer-Lambert calibration
curves, quantify unknowns, and compare the measurement against a spectral
forward model built from illuminant, camera-sensitivity and analyte spectra.
Calibrations can be kept and compared side by side, and exported as a zip,
an Excel workbook or a self-contained HTML report.

Run:  streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from imagelab import __version__, engine, forward, report, roi, theme
from imagelab.core import VENDORED_FROM
from imagelab.core.fitting import AUTO_FIT_RULE
from imagelab.core.plotting import order_channels

ASSETS = Path(__file__).resolve().parent / "assets"
LOGOS = [ASSETS / "bcmaterials_logo_short.png", ASSETS / "med_group_logo.png"]
st.set_page_config(
    page_title="image-lab",
    page_icon=str(ASSETS / "bcmaterials_symbol.png"),
    layout="wide",
)
# Explanatory text at a readable measure (about 70 characters); tables and charts
# keep the full width of the wide layout.
st.markdown(
    "<style>[data-testid='stMarkdownContainer'] p, [data-testid='stMarkdownContainer'] li,"
    "[data-testid='stCaptionContainer'] {max-width: 72ch;}</style>",
    unsafe_allow_html=True,
)

# Channels fit_l_cam can match (those predict_absorbance returns); display adds the rest.
MODEL_CHANNELS = ["R", "G", "B", "BdivG", "RdivG", "RdivB", "GdivB"]
DISPLAY_CHANNELS = [*MODEL_CHANNELS, "BdivR", "GdivR"]
RANGE_EXPLICIT, RANGE_AUTO = "Up to a concentration", "Automatic (curvature test)"
CAL_DEFAULTS = {
    "cal_range": RANGE_EXPLICIT,
    "cal_force_zero": False,
    "cal_ratios": ["BdivG", "RdivG"],
    "cal_main": "B",
    "cal_keep_below_black": False,
}
# Calibration parameters as the stale-results warning names them.
PARAM_LABELS = {
    "force_zero": "force through origin",
    "max_fit_conc_um": "linear range limit (µM; None = automatic)",
    "highlight_channel": "channel for the summary numbers",
    "ratio_channels": "ratio channels",
    "raw_clip_below_black": "RAW clip below black level",
    "roi_viewer_xywh": "ROI",
}
CALIBRATE = "Calibrate"  # one verb for the button, the status and every message


# ─── Session state ────────────────────────────────────────────────────────────


def _init_state() -> None:
    ss = st.session_state
    ss.setdefault("ws", engine.Workspace())
    ss.setdefault("edits", {})  # (set, file) → {"role", "conc_um"}
    ss.setdefault("editor_v", 0)
    ss.setdefault("roi", None)
    ss.setdefault("roi_source", "default — no ROI chosen yet")
    ss.setdefault("roi_result", None)
    ss.setdefault("calib", None)
    ss.setdefault("drag_t", None)
    ss.setdefault("saved_ids", {})  # (uploader index, file_id) → path written for it
    ss.setdefault("runs", [])  # calibrations kept for side-by-side comparison
    # Calibration form; widgets read these keys, and a loaded configuration writes them.
    for k, v in CAL_DEFAULTS.items():
        ss.setdefault(k, v)


_init_state()
ss = st.session_state
ws: engine.Workspace = ss.ws


@st.cache_data(show_spinner=False, max_entries=64)
def cached_preview(path: str, mtime: float):
    """Preview image + scale, cached per file version (RAW demosaic is slow)."""
    return engine.preview(Path(path))


def preview_of(p: Path):
    """Cached preview for a workspace file."""
    return cached_preview(str(p), p.stat().st_mtime)


@st.cache_data(show_spinner=False, max_entries=512)
def cached_format(path: str, mtime: float) -> str:
    """Format label of a file ('RAW', 'JPEG 8-bit'... or 'unsupported: why')."""
    return engine.file_format(Path(path))


@st.cache_data(show_spinner=False, max_entries=512)
def cached_dims(path: str, mtime: float) -> tuple[int, int]:
    """Viewer-space (width, height) of a file; RAW headers are slow to open."""
    return engine.images.probe_dims(Path(path))


def roi_problems(meta: pd.DataFrame, roi_xywh) -> list[str]:
    """Every used, readable image that does not contain the whole ROI."""
    used = meta[(meta["role"] != "exclude") & ~meta["format"].str.startswith(engine.UNSUPPORTED)]
    dims = {}
    for _, r in used.iterrows():
        p = ws.uploads / r["set"] / r["file"]
        dims[f"{r['set']} / {r['file']}"] = cached_dims(str(p), p.stat().st_mtime)
    return engine.roi_errors(dims, roi_xywh)


def display_width(img) -> int | str:
    """Portrait previews at a fixed width so they do not fill several screens."""
    return 440 if img.height > img.width else "stretch"


def sci(v: float, digits: int = 3) -> str:
    """Compact scientific notation: 2.314e-4, not 2.314e-04."""
    mant, exp = f"{v:.{digits}e}".split("e")
    return f"{mant}e{int(exp)}"


def conc(v: float) -> str:
    """A concentration in µM with 3 significant figures and never an exponent above 1."""
    return f"{v:.0f}" if abs(v) >= 1000 else f"{v:.3g}"


def show_chart(chart) -> None:
    """An Altair chart in the shared image-lab style (theme.brand_chart, not Streamlit's)."""
    st.altair_chart(theme.brand_chart(chart), width="stretch", theme=None)


def channel_legend() -> alt.Legend:
    """Legend showing ratio channels as B/G rather than their internal name BdivG."""
    js = "{" + ",".join(f"'{k}':'{v}'" for k, v in engine.RATIO_LABELS.items()) + "}"
    return alt.Legend(title="Channel", labelExpr=f"{js}[datum.label] || datum.label")


def color_scale(channels: list[str]) -> alt.Scale:
    """Channel → colour, identical to the static calibration figures."""
    return alt.Scale(domain=channels, range=[theme.channel_color(c) for c in channels])


def current_meta() -> pd.DataFrame:
    """File table: every uploaded file with its (guessed or edited) role and [c]."""
    rows = []
    for set_dir in sorted(ws.uploads.glob("*")) if ws.uploads.exists() else []:
        for f in sorted(set_dir.iterdir()):
            key = (set_dir.name, f.name)
            role, conc = engine.guess_role(f.name)
            e = ss.edits.get(key, {})
            rows.append(
                {
                    "set": set_dir.name,
                    "file": f.name,
                    "role": e.get("role", role),
                    "conc_um": e.get("conc_um", conc),
                    "format": cached_format(str(f), f.stat().st_mtime),
                }
            )
    return pd.DataFrame(rows, columns=["set", "file", "role", "conc_um", "format"])


def _apply_editor_changes() -> None:
    """Fold data_editor deltas into ss.edits, then reset the editor."""
    view: pd.DataFrame = ss.meta_view
    delta = ss[f"meta_editor_{ss.editor_v}"]["edited_rows"]
    for idx, changes in delta.items():
        r = view.iloc[int(idx)]
        key = (r["set"], r["file"])
        cur = ss.edits.get(key, {"role": r["role"], "conc_um": r["conc_um"]})
        cur.update(changes)
        ss.edits[key] = cur
    ss.editor_v += 1
    ss.calib = None  # results no longer match the table


def form_settings(fmt: str | None) -> dict:
    """Calibration parameters as last submitted in the form (manifest keys)."""
    ratios, main = list(ss.cal_ratios), ss.cal_main
    if main in engine.RATIO_LABELS and main not in ratios:
        ratios.append(main)  # a ratio chosen as main channel is computed even if not ticked
    return {
        "force_zero": bool(ss.cal_force_zero),
        "max_fit_conc_um": float(ss.cal_max_fit) if ss.cal_range == RANGE_EXPLICIT else None,
        "highlight_channel": main,
        "ratio_channels": ratios,
        "raw_clip_below_black": (not ss.cal_keep_below_black) if fmt == "RAW" else None,
    }


def data_key(meta: pd.DataFrame) -> tuple:
    """What the calibration read: every file with its role, [c] and content hash."""
    return tuple(
        (r.set, r.file, r.role, None if pd.isna(r.conc_um) else float(r.conc_um),
         ws.hashes.get(ws.uploads / r.set / r.file))
        for r in meta.itertuples()
    )  # fmt: skip


def stale_reasons(meta: pd.DataFrame) -> list[str]:
    """What differs between the stored calibration and the current settings and data."""
    if not ss.calib:
        return []
    was = ss.calib["params"]
    now = {
        **form_settings(engine.calibration_format(meta)),
        "roi_viewer_xywh": list(ss.roi) if ss.roi else None,
    }
    out = [f"{PARAM_LABELS[k]}: {was.get(k)} → {v}" for k, v in now.items() if was.get(k) != v]
    if ss.calib.get("data_key") != data_key(meta):
        out.append("the images, their roles or their concentrations")
    return out


def apply_config(text: str) -> None:
    """Load roles, concentrations, ROI and calibration settings from a saved YAML."""
    edits, p, records = engine.parse_config(text)
    ss.edits.update(edits)
    ss.editor_v += 1
    if p["roi_viewer_xywh"] is not None:
        ss.roi = tuple(p["roi_viewer_xywh"])
        for k, v in zip("xywh", ss.roi):
            ss[f"roi_{k}"] = v
    else:
        ss.roi = None
    ss.roi_source = p["roi_source"] or "loaded from a configuration"
    ss.roi_result = None
    if p["force_zero"] is not None:
        ss.cal_force_zero = bool(p["force_zero"])
    if p["max_fit_conc_um"] is None:
        ss.cal_range = RANGE_AUTO
    else:
        ss.cal_range, ss.cal_max_fit = RANGE_EXPLICIT, float(p["max_fit_conc_um"])
    if p["ratio_channels"] is not None:
        ss.cal_ratios = list(p["ratio_channels"])
    if p["highlight_channel"]:
        ss.cal_main = p["highlight_channel"]
    if p["raw_clip_below_black"] is not None:
        ss.cal_keep_below_black = not p["raw_clip_below_black"]
    ss.calib = None
    n_up = sum((ws.uploads / s / f).exists() for s, f in edits)
    loaded = (
        f"Configuration loaded: {len(edits)} files, {n_up} of them uploaded. "
        "Files uploaded later under the same set and name take their saved role."
    )
    msgs = [("success", loaded)]
    bad = engine.config_mismatches(ws, records)
    if bad:
        msgs.append(("warning", "These files differ from the ones the configuration was saved "
                     "with (SHA-256): " + ", ".join(bad)))  # fmt: skip
    ss.cfg_msgs = msgs


# ─── Sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    # Both logos at one optical height; BCMaterials in its short version so it reads.
    lg = st.columns([1.25, 1], vertical_alignment="center")
    lg[0].image(str(LOGOS[0]), width="stretch")
    lg[1].image(str(LOGOS[1]), width="stretch")
    st.title("image-lab")
    st.caption(f"Camera colorimetry, version {__version__}")
    st.divider()
    status_box = st.container()  # filled at the end of the run, after the tabs act
    st.divider()
    with st.expander("Configuration"):
        st.caption("Roles, concentrations, ROI and calibration settings as YAML, without the "
                   "images. A calibration manifest (imagelab_manifest.yaml) loads too.")  # fmt: skip
        cfg_up = st.file_uploader("Load", type=["yaml", "yml"], key="cfg_up")
        if cfg_up is not None and cfg_up.file_id != ss.get("cfg_loaded"):
            ss.cfg_loaded = cfg_up.file_id  # apply once per upload, not on every rerun
            try:
                apply_config(cfg_up.getvalue().decode("utf-8"))
            except (ValueError, UnicodeDecodeError) as exc:
                ss.cfg_msgs = [("error", f"Configuration not loaded: {exc}")]
        for kind, msg in ss.get("cfg_msgs", []):
            getattr(st, kind)(msg)
        cfg_save_box = st.container()  # the download needs the file table, built below
    st.divider()
    if st.button("Start over", help="Delete all uploads and results of this session"):
        ws.reset()
        for k in list(ss.keys()):
            del ss[k]
        st.rerun()

# Only the first three steps are a sequence; the rest are optional, parallel branches.
TABS = ["1 Images", "2 ROI", "3 Calibration", "Unknowns", "Forward model", "Compare", "About"]
tab_img, tab_roi, tab_cal, tab_unk, tab_fwd, tab_cmp, tab_about = st.tabs(TABS)


def blank_of(meta: pd.DataFrame, set_name: str) -> Path | None:
    """Upload path of the first readable blank of a set."""
    b = meta[
        (meta["set"] == set_name)
        & (meta["role"] == "blank")
        & ~meta["format"].str.startswith(engine.UNSUPPORTED)
    ]
    return ws.uploads / set_name / b["file"].iloc[0] if len(b) else None


def series_tiles(meta: pd.DataFrame, roi_xywh) -> tuple[list, list[str], str | None]:
    """ROI tiles of one set: its blank, then one image per standard by concentration.

    The colour change along the series is what the whole analysis measures, so it is
    the one striking element of the interface. The ROI is used when it fits every
    image of the set; otherwise the centre of each image is shown.
    """
    sets = [s for s in sorted(meta["set"].unique()) if blank_of(meta, s) is not None]
    if not sets:
        return [], [], None
    set_name = sets[0]
    grp = meta[(meta["set"] == set_name) & (meta["role"] == "sample")
               & ~meta["format"].str.startswith(engine.UNSUPPORTED)]  # fmt: skip
    grp = grp.dropna(subset=["conc_um"]).sort_values("conc_um").drop_duplicates("conc_um")
    picks = [(blank_of(meta, set_name), "blank")] + [
        (ws.uploads / set_name / r.file, f"{r.conc_um:g} µM") for r in grp.itertuples()
    ]
    use_roi = roi_xywh if not roi_problems(meta[meta["set"] == set_name], roi_xywh) else None
    tiles, labels = [], []
    for path, label in picks:
        try:
            img, scale = preview_of(path)
        except engine.read_errors():
            continue
        tiles.append(engine.roi_crop(img, use_roi, scale))
        labels.append(label)
    return tiles, labels, set_name


def show_series(meta: pd.DataFrame, roi_xywh) -> None:
    """The strip of ROI tiles, with a caption saying what is shown."""
    tiles, labels, set_name = series_tiles(meta, roi_xywh)
    if len(tiles) < 2:
        return
    st.image(tiles, caption=labels, width=96)
    where = "the ROI" if roi_xywh is not None else "the centre of each image"
    st.caption(f"{set_name}: {where}, blank first, then the standards by concentration.")


# ─── 1 Images ─────────────────────────────────────────────────────────────────


def render_images() -> None:
    """Tab body (a function so an early return only ends this tab)."""
    strip_box = st.container()  # filled once this run's uploads are on disk
    st.subheader("Upload acquisition sets")
    st.markdown(
        "Upload one **set** per replicate series: a blank and the standards, photographed "
        "under the same conditions. Each image is compared with the blank of its own set."
    )
    with st.expander("File names, roles and formats"):
        st.markdown(
            "Roles and concentrations are read from names such as `Blank_IMG01.dng`, "
            "`Dark_IMG00.dng` or `125uM_IMG02.dng` (also `7,8µM`, `2mM`); you can correct "
            "them in the table. Several blanks in a set are averaged. A dark frame (lens "
            "capped, same exposure) is optional and is subtracted from every image of its "
            "set.\n\n"
            "RAW files (DNG, CR2, NEF, ARW…) are read as linear sensor data. JPEG, PNG and "
            "TIFF are linearised with the sRGB transfer function."
        )
    n_sets = st.number_input("Number of replicate sets", 1, 12, 3)
    cols = st.columns(min(int(n_sets), 4))
    current = {}
    for i in range(int(n_sets)):
        with cols[i % len(cols)]:
            current[i] = st.file_uploader(
                f"Set {i + 1}",
                accept_multiple_files=True,
                key=f"up_{i}",
                type=sorted(e.lstrip(".") for e in engine.images.RAW_EXT | engine.images.STD_EXT),
            ) or []  # fmt: skip
    # Removing a file (✕) or a whole set removes it from the analysis too.
    for p in engine.sync_uploads(ws, ss.saved_ids, current):
        ss.edits.pop((p.parent.name, p.name), None)

    meta = current_meta()
    if meta.empty:
        return
    with strip_box:
        show_series(meta, ss.roi)

    st.subheader("Check roles and concentrations")
    ss.meta_view = meta
    st.data_editor(
        meta,
        key=f"meta_editor_{ss.editor_v}",
        on_change=_apply_editor_changes,
        hide_index=True,
        width="stretch",
        disabled=["set", "file", "format"],
        column_config={
            "role": st.column_config.SelectboxColumn(
                "Role", options=list(engine.ROLES), required=True,
                help="blank: reference (several per set are averaged); dark: lens-capped "
                "frame, subtracted; exclude: ignore this image.",
            ),
            "conc_um": st.column_config.NumberColumn(
                "Concentration (µM)", min_value=0.0, format="%.4g"
            ),
            "format": st.column_config.TextColumn(
                "Format", help="Every image of a calibration must share one format and depth."
            ),
        },
    )  # fmt: skip
    labels = meta["set"] + " / " + meta["file"]
    with st.expander("Set the role of several images at once"):
        picks = st.multiselect("Images", labels, key="bulk_files")
        a, b = st.columns([2, 1], vertical_alignment="bottom")
        role = a.selectbox("Role", list(engine.ROLES), key="bulk_role")
        if b.button("Apply", disabled=not picks):
            for r in meta[labels.isin(picks)].itertuples():
                ss.edits[(r.set, r.file)] = {"role": role, "conc_um": r.conc_um}
            ss.editor_v += 1
            ss.calib = None
            del ss["bulk_files"]
            st.rerun()
    errors, warnings = engine.validate(meta)
    for e in errors:
        st.error(e)
    for w in warnings:
        st.warning(w)
    if not errors:
        n_used = (meta["role"] != "exclude").sum()
        k = meta["set"].nunique()
        st.success(f"{k} set{'s' if k != 1 else ''} and {n_used} images ready.")

    with st.expander("Preview an image"):
        pick = st.selectbox("Image", labels)
        s_name, f_name = pick.split(" / ", 1)
        try:
            img, _ = preview_of(ws.uploads / s_name / f_name)
            st.image(img, caption=f_name, width="stretch")
        except engine.read_errors():
            fmt = meta.loc[labels == pick, "format"].iloc[0]
            st.error(fmt[len(engine.UNSUPPORTED) :] if fmt.startswith(engine.UNSUPPORTED)
                     else f"{f_name} cannot be displayed.")  # fmt: skip


with tab_img:
    render_images()

meta = current_meta()
errors, _ = engine.validate(meta)


# ─── 2 ROI ────────────────────────────────────────────────────────────────────


def render_roi_tab() -> None:
    """Tab body (a function so an early return only ends this tab)."""
    st.subheader("Measurement region (ROI)")
    if meta.empty:
        st.info("Upload images first.")
        return
    sets_with_blank = [s for s in sorted(meta["set"].unique()) if blank_of(meta, s) is not None]
    if not sets_with_blank:
        st.warning("Mark a blank in at least one set first.")
        return

    c_left, c_right = st.columns([1, 2])
    with c_left:
        mode = st.radio(
            "Selection",
            ["Automatic", "Draw by hand", "Whole image"],
            help="Automatic picks the window with the lowest spatial CV in the blank and "
            "the most stable blank-corrected signal across standards.",
        )
        if mode == "Automatic":
            st.caption(
                "Automatic assumes the cuvette fills the frame. It rewards uniform regions, "
                "and a background without analyte is uniform too: check below that the box "
                "sits on the sample in every set."
            )
        ref_set = st.selectbox("Reference set", sets_with_blank)
        ref_blank = blank_of(meta, ref_set)
        full_w, full_h = engine.images.probe_dims(ref_blank)
        st.caption(f"Image size (as displayed): {full_w} × {full_h} px")

        if mode == "Automatic":
            ch_opts = engine.format_channels(
                cached_format(str(ref_blank), ref_blank.stat().st_mtime)
            )
            channel = st.selectbox("Channel", ch_opts, index=ch_opts.index("B"),
                                   help="Usually the channel that absorbs most for your "
                                   "analyte.")  # fmt: skip
            block = st.number_input(
                "Block size (px)", 10, 1000, 100, step=10,
                help="Side of the square cells over which CV is computed.",
            )  # fmt: skip
            gh, gw = full_h // block, full_w // block  # grid as the image is displayed
            c1, c2 = st.columns(2)
            win_h = c1.number_input("Window height (blocks)", 1, max(1, gh), min(4, max(1, gh)))
            win_w = c2.number_input("Window width (blocks)", 1, max(1, gw), min(8, max(1, gw)))
            search_aspect = st.checkbox(
                "Search best aspect ratio at the same area",
                help="Keeps height × width fixed and tries every shape that fits — avoids "
                "windows forced against high-CV frame edges.",
            )
            st.caption(
                f"Block grid: {gw} wide × {gh} tall; window = {win_w * block} px wide × "
                f"{win_h * block} px tall"
            )
            if st.button("Find ROI", type="primary"):
                samples = [
                    ws.uploads / ref_set / f
                    for f in meta[
                        (meta["set"] == ref_set)
                        & (meta["role"] == "sample")
                        & ~meta["format"].str.startswith(engine.UNSUPPORTED)
                    ]["file"]
                ]
                with st.spinner("Scoring homogeneity…"):
                    try:
                        # The search runs on the sensor grid; a phone RAW stored in
                        # landscape and shown in portrait has its axes swapped.
                        rotated = engine.images.is_raw(ref_blank) and (
                            engine.images.probe_raw(ref_blank)["flip"] in (5, 6)
                        )
                        sh, sw = (win_w, win_h) if rotated else (win_h, win_w)
                        res = roi.select_roi(
                            ref_blank, samples, channel, int(block), int(sh), int(sw),
                            search_aspect,
                        )  # fmt: skip
                        ss.roi_result = res
                        ss.roi = res.roi
                        ss.roi_source = (
                            f"automatic: {ref_set}, channel {channel}, block {res.block_px} px, "
                            f"window {res.roi[2]} × {res.roi[3]} px, score {res.score:.4f}"
                        )
                        ss.calib = None
                    except engine.read_errors() as exc:
                        st.error(str(exc))

        elif mode == "Whole image":
            if st.button("Use whole image"):
                ss.roi, ss.roi_source, ss.calib = None, "chosen by the user", None

        else:
            st.markdown("Drag a rectangle on the image, then fine-tune the numbers.")
            cur = ss.roi or (full_w // 4, full_h // 4, full_w // 2, full_h // 2)
            for k, v in zip("xywh", cur):
                ss.setdefault(f"roi_{k}", int(v))

    with c_right:
        img, scale = preview_of(ref_blank)
        if mode == "Draw by hand":
            shown = engine.draw_roi(img, ss.roi, scale)
            val = streamlit_image_coordinates(shown, key="roi_drag", click_and_drag=True,
                                              width=display_width(img))  # fmt: skip
            if val and val.get("unix_time") != ss.drag_t and val.get("x1") != val.get("x2"):
                ss.drag_t = val["unix_time"]
                k = scale * img.width / val["width"]  # displayed px → viewer px
                x0, x1 = sorted((val["x1"], val["x2"]))
                y0, y1 = sorted((val["y1"], val["y2"]))
                ss.roi_x, ss.roi_y = round(x0 * k), round(y0 * k)
                ss.roi_w, ss.roi_h = max(1, round((x1 - x0) * k)), max(1, round((y1 - y0) * k))
            with c_left:
                a, b = st.columns(2)
                x = a.number_input("x", 0, full_w - 1, key="roi_x")
                y = b.number_input("y", 0, full_h - 1, key="roi_y")
                w = a.number_input("width", 1, full_w, key="roi_w")
                h = b.number_input("height", 1, full_h, key="roi_h")
                if x + w > full_w or y + h > full_h:
                    st.error("ROI extends beyond the image.")
                elif st.button("Use this ROI", type="primary"):
                    ss.roi = (int(x), int(y), int(w), int(h))
                    ss.roi_source, ss.calib = "drawn by hand", None
                    st.rerun()
        else:
            st.image(engine.draw_roi(img, ss.roi, scale), width=display_width(img),
                     caption=f"{ref_blank.name}, ROI {ss.roi or 'whole image'}")  # fmt: skip

    if mode == "Automatic" and ss.roi_result is not None:
        res: roi.RoiResult = ss.roi_result
        st.markdown("**Homogeneity maps** (lower = better; box = selected ROI)")
        vmaps, vext = res.viewer_maps()
        figs = st.columns(3)
        maps = [
            ("Blank CV (%)", vmaps["blank_cv"], "plasma"),
            ("Signal CV across standards (%)", vmaps["signal_cv"], "plasma"),
            ("Combined score", vmaps["combined"], "RdYlGn_r"),
        ]
        for col, (title, data, cmap) in zip(figs, maps):
            with theme.mpl_style():
                fig, ax = plt.subplots(figsize=(4, 4))
                im = ax.imshow(data, cmap=cmap, extent=vext, aspect="equal")
                fig.colorbar(im, ax=ax, shrink=0.8)
                rx, ry, rw, rh = res.roi
                ax.add_patch(plt.Rectangle((rx, ry), rw, rh, fill=False, ec=theme.ORANGE, lw=2.5))
                ax.set_title(title, fontsize=10)
                ax.tick_params(labelsize=7)
                col.pyplot(fig)
                plt.close(fig)

    st.markdown("**ROI on the blank of every set.** Check that it sits on the sample in all.")
    thumbs = st.columns(min(len(sets_with_blank), 4))
    for i, s_name in enumerate(sets_with_blank):
        b = blank_of(meta, s_name)
        im_b, sc_b = preview_of(b)
        thumbs[i % len(thumbs)].image(engine.draw_roi(im_b, ss.roi, sc_b), caption=s_name,
                                      width="stretch")  # fmt: skip
    for msg in roi_problems(meta, ss.roi):
        st.error(msg)


with tab_roi:
    render_roi_tab()

# ─── 3 Calibration ────────────────────────────────────────────────────────────


def render_calibration() -> None:
    """Tab body (a function so an early return only ends this tab)."""
    st.subheader("Absorbance and Beer-Lambert calibration")
    st.markdown(
        r"For each channel, $A = -\log_{10}(\bar I_\mathrm{sample}/\bar I_\mathrm{blank})$ "
        "with means over the ROI. Images of one concentration within a set are averaged "
        "first, then the sets, and a linear fit is made over the linear range. "
        "LOD = 3.3 s<sub>y/x</sub>/|slope|, LOQ = 10 s<sub>y/x</sub>/|slope| (ICH Q2); "
        "with two or more blanks in a set, also from the SD of the blanks.",
        unsafe_allow_html=True,
    )
    fmt = engine.calibration_format(meta)
    concs = meta.loc[meta["role"] == "sample", "conc_um"].dropna() if not meta.empty else []
    top = float(concs.max()) if len(concs) else 1000.0
    # The limit follows the top standard until the user types another value.
    if ss.get("cal_max_fit") is None or ss.cal_max_fit == ss.get("cal_top"):
        ss.cal_max_fit = top
    ss.cal_top = top
    main_opts = [*engine.format_channels(fmt), "GmB", *engine.RATIO_LABELS]
    if ss.cal_main not in main_opts:  # e.g. G1 kept from a RAW upload, now sRGB
        ss.cal_main = "B"

    # A form: nothing is recomputed until Calibrate, so the results on screen always
    # belong to the settings that were submitted (REVIEW.md finding 21). The linear
    # range comes first and largest: it changes the result more than anything else.
    with st.form("calib_form", border=False):
        c1, c3 = st.columns([3, 2], gap="large")
        with c1:
            st.radio(
                "**Linear range**", [RANGE_EXPLICIT, RANGE_AUTO], key="cal_range",
                horizontal=True,
                help="Of all the settings, this one changes the result most. Automatic: "
                + AUTO_FIT_RULE,
            )  # fmt: skip
            st.number_input("Fit standards up to (µM)", min_value=0.0, key="cal_max_fit",
                            help=f"Used with '{RANGE_EXPLICIT}'.")  # fmt: skip
            st.selectbox(
                "Channel for the summary numbers", main_opts, key="cal_main",
                format_func=lambda ch: engine.RATIO_LABELS.get(ch, ch),
                help="Its slope, R², LOD and LOQ head the results. Offered: the channels of "
                "the images loaded" + (f" ({fmt})" if fmt else "") + ", G − B, and the ratio "
                "channels. A ratio chosen here is computed even if it is not ticked.",
            )  # fmt: skip
        c3.caption("Other settings")
        c3.multiselect(
            "Ratio channels (cancel drift shared by both channels)",
            list(engine.RATIO_LABELS),
            key="cal_ratios",
            format_func=lambda ch: engine.RATIO_LABELS[ch],
            help="A_P/R = A_P − A_R, computed per image. Any intensity change shared by the "
            "two channels between blank and sample (illumination drift, exposure) cancels. "
            "Choose a reference channel the analyte does not absorb in.",
        )
        c3.toggle("Force through origin", key="cal_force_zero")
        if fmt == "RAW":
            c3.toggle(
                "RAW: keep pixels below the black level",
                key="cal_keep_below_black",
                help="Off (as in the reference pipeline): pixels below the black level are set "
                "to 0 before averaging, which biases dark ROIs upwards. On: they stay in the "
                "mean, so read noise averages out. Changes absorbances at high concentration only.",
            )
        submitted = st.form_submit_button(CALIBRATE, type="primary")
        st.caption(f"Changes to these settings apply when you press {CALIBRATE}.")
    n_dark = int((meta["role"] == "dark").sum()) if not meta.empty else 0

    roi_errs = [] if errors else roi_problems(meta, ss.roi)
    if meta.empty:
        st.info("No images yet. Start in **1 Images**.")
    elif errors:
        st.warning("Some images cannot be used yet. The problems are listed in **1 Images**.")
    elif roi_errs:
        st.error("The ROI does not fit every image. Choose another in **2 ROI**.")
        for msg in roi_errs:
            st.caption(msg)
    elif submitted:
        cfg = form_settings(fmt)
        with st.spinner("Computing absorbances and fits…"):
            set_dirs, name_map = engine.stage_sets(ws, meta)
            clip_black = cfg["raw_clip_below_black"] is not False
            run = engine.run_calibration(
                ws, set_dirs, ss.roi, cfg["force_zero"], cfg["max_fit_conc_um"],
                cfg["highlight_channel"], ratios=cfg["ratio_channels"], name_map=name_map,
                clip_black=clip_black,
            )  # fmt: skip
            if run["ok"]:
                params = {
                    "roi_viewer_xywh": list(ss.roi) if ss.roi else None,
                    "roi_source": ss.roi_source,
                    "image_format": run["format"],
                    **cfg,
                    "linear_range_rule": run["fit_rule"],
                    "dark_frames": n_dark,
                    "concentration_merge_tolerance": engine.MERGE_TOL,
                }
                mpath = engine.write_manifest(ws, meta, name_map, params, run["warnings"])
                ss.calib = {
                    **run,
                    "res": engine.load_results(run["dir"], name_map),
                    "highlight": cfg["highlight_channel"],
                    "params": params,
                    "dark": n_dark > 0,
                    "clip_black": clip_black,
                    "manifest_sha256": engine.sha256(mpath),
                    "data_key": data_key(meta),
                }
            else:
                ss.calib = None
                st.error("The calibration could not be computed. The log says why.")
                st.code(run["log"])

    if ss.calib:
        stale = stale_reasons(meta)
        if stale:
            st.warning(
                "**These results are out of date.** Changed since they were computed: "
                + "; ".join(stale)
                + f". Press {CALIBRATE} to recompute."
            )
        res = ss.calib["res"]
        p = ss.calib["params"]  # what produced the results, not what the form shows now
        show_series(meta, tuple(p["roi_viewer_xywh"]) if p["roi_viewer_xywh"] else None)
        fit = res["fit"].set_index("channel")
        channels = order_channels(fit.index.tolist())
        main = ss.calib["highlight"] if ss.calib["highlight"] in fit.index else channels[0]
        f = fit.loc[main]
        # Widths and formats chosen so no number is truncated at the wide layout.
        m = st.columns([1.3, 1, 1, 1, 1.2])
        m[0].metric(f"Slope ({main}), µM⁻¹", sci(f.slope))
        m[0].caption(f"± {sci(f.slope_ci95, 2)} (95% CI)")
        m[1].metric("R² (uncentred)" if p["force_zero"] else "R²", f"{f.r2:.4f}")
        m[2].metric("LOD", f"{conc(f.lod)} µM")
        m[3].metric("LOQ", f"{conc(f.loq)} µM")
        m[2].caption("from the regression residuals")
        if np.isfinite(f.get("lod_blank", np.nan)):
            m[3].caption(f"From blank replicates ({int(f.blank_dof)} dof): LOD "
                         f"{conc(f.lod_blank)}, LOQ {conc(f.loq_blank)} µM")  # fmt: skip
        m[4].metric("Linear up to", f"{conc(f.max_fit_conc)} µM")
        m[4].caption(f"{int(f.n_fit_points)} concentrations in the fit")
        st.caption(f"Linear range rule: {ss.calib['fit_rule']} Image format: "
                   f"{ss.calib['format']}.")  # fmt: skip
        if ss.calib["format"].startswith("JPEG"):
            st.warning(engine.JPEG_WARNING)
        if ss.calib["warnings"]:
            with st.expander(f"{len(ss.calib['warnings'])} data-quality warnings", expanded=True):
                for w in ss.calib["warnings"]:
                    st.warning(w)

        show = st.multiselect("Channels", channels, default=[main])
        logx = st.toggle("Log concentration axis", False)
        cal = res["calibration"][res["calibration"]["channel"].isin(show)].copy()
        cal["lo"] = cal["absorbance_mean"] - cal["absorbance_std"]
        cal["hi"] = cal["absorbance_mean"] + cal["absorbance_std"]
        cal = cal.merge(
            res["residuals"][["channel", "concentration_um", "in_fit"]],
            on=["channel", "concentration_um"],
        )
        cal["Fitted"] = np.where(cal["in_fit"], "in linear fit", "excluded")
        lines = []
        for ch in show:
            if ch in fit.index:
                xs = np.linspace(0 if not logx else cal["concentration_um"].min(),
                                 fit.loc[ch, "max_fit_conc"], 50)  # fmt: skip
                lines.append(pd.DataFrame({"concentration_um": xs, "channel": ch,
                    "fit": fit.loc[ch, "slope"] * xs + fit.loc[ch, "intercept"]}))  # fmt: skip
        xenc = alt.X("concentration_um:Q", title="Concentration (µM)",
                     scale=alt.Scale(type="log") if logx else alt.Scale(domainMin=0))  # fmt: skip
        cs = color_scale(show)
        base = alt.Chart(cal).encode(
            x=xenc, color=alt.Color("channel:N", scale=cs, legend=channel_legend())
        )
        pts = base.mark_point(size=70, strokeWidth=2).encode(
            y=alt.Y("absorbance_mean:Q", title="Absorbance"),
            fill=alt.condition(
                "datum.in_fit", alt.Color("channel:N", scale=cs), alt.value("transparent")
            ),
            shape=alt.Shape("Fitted:N", title=""),
            tooltip=[
                alt.Tooltip("channel:N"),
                alt.Tooltip("concentration_um:Q", title="c (µM)", format=".4g"),
                alt.Tooltip("absorbance_mean:Q", title="A mean", format=".4f"),
                alt.Tooltip("absorbance_std:Q", title="A SD", format=".4f"),
                alt.Tooltip("n_replicates:Q", title="n"),
                alt.Tooltip("Fitted:N"),
            ],
        )
        bars = base.mark_rule(strokeWidth=1.5).encode(y="lo:Q", y2="hi:Q")
        layers = [bars, pts]
        if lines:
            ld = pd.concat(lines)
            layers.insert(0, alt.Chart(ld).mark_line(strokeWidth=2, strokeDash=[6, 3]).encode(
                x=xenc, y="fit:Q", color=alt.Color("channel:N", scale=cs)))  # fmt: skip
        show_chart(alt.layer(*layers).properties(height=420).interactive())
        st.caption("Points: mean ± SD over replicate sets (no bar with a single set). Hollow "
                   "points are outside the linear range. Dashed lines: least-squares fit.")  # fmt: skip

        t1, t2, t3, t4 = st.tabs(["Fit results", "Calibration table", "Per image", "Figures"])
        t1.dataframe(res["fit"], hide_index=True, width="stretch")
        t2.dataframe(res["calibration"], hide_index=True, width="stretch")
        t3.dataframe(res["absorbance"], hide_index=True, width="stretch")
        with t4:
            for name in ["beer_lambert_plot", "residuals_plot", "beer_lambert_linear_plot",
                         "beer_lambert_log_plot"]:  # fmt: skip
                p = ss.calib["dir"] / f"{name}.png"
                if p.exists():
                    st.image(str(p), caption=p.name)
        with st.expander("Summary (Markdown, paper-ready)"):
            st.markdown((ss.calib["dir"] / "beer_lambert_summary.md").read_text("utf-8"))
        with st.expander("Processing log"):
            st.code(ss.calib["log"])
        render_exports(meta)
        render_keep_run()


def render_exports(meta: pd.DataFrame) -> None:
    """Zip, Excel and HTML downloads of the calibration on screen, built on click."""
    calib = ss.calib
    # Unknowns go into the exports only if they were quantified with this calibration.
    unk = ss.get("unk") if ss.get("unk_manifest") == calib.get("manifest_sha256") else None
    extra = {"unknowns_files": ss.get("unk_files", [])} if unk is not None else {}
    roi_cal = calib["params"]["roi_viewer_xywh"]

    def html_data() -> str:
        tiles, labels, _ = series_tiles(meta, tuple(roi_cal) if roi_cal else None)
        return report.html_report(
            calib["dir"], calib.get("manifest_sha256"), calib["highlight"], unk,
            report.strip_png(tiles, labels) or None, LOGOS, extra,
        )  # fmt: skip

    st.markdown("**Download**")
    c = st.columns(3)
    # on_click="ignore": a click that reruns the app re-registers every button's deferred
    # file, so a second button pressed before the rerun ends fetches a dead id and the
    # download fails silently (seen with Streamlit 1.65).
    c[0].download_button(
        "Results (zip)", lambda: engine.zip_dir(calib["dir"]), on_click="ignore",
        file_name="imagelab_calibration.zip", mime="application/zip", width="stretch",
        help="CSVs, figures, summary and imagelab_manifest.yaml (inputs with SHA-256 "
        "checksums and every parameter used).",
    )  # fmt: skip
    c[1].download_button(
        "Workbook (Excel)",
        lambda: report.excel_bytes(calib["dir"], calib.get("manifest_sha256"), unk, extra),
        file_name="imagelab_results.xlsx", width="stretch", on_click="ignore",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        help="One sheet per table (fit, calibration, per image, residuals"
        + (", unknowns" if unk is not None else "") + "), plus provenance, parameters, "
        "input files with SHA-256, and warnings.",
    )  # fmt: skip
    c[2].download_button(
        "Report (HTML)", html_data, file_name="imagelab_report.html", mime="text/html",
        width="stretch", on_click="ignore",
        help="One self-contained page: result, figures, tables, parameters, input files and "
        "the manifest. Opens offline and prints to PDF from the browser.",
    )  # fmt: skip


def render_keep_run() -> None:
    """Keep the calibration on screen for the Compare tab."""
    sha = ss.calib.get("manifest_sha256")
    kept = next((r for r in ss.runs if r["manifest_sha256"] == sha), None)
    st.markdown("**Compare with other calibrations**")
    # A form, so typing a name and pressing the button is one action, not two reruns.
    with st.form("keep_form", border=False):
        a, b = st.columns([3, 1], vertical_alignment="bottom")
        label = a.text_input("Name", placeholder="e.g. LED, RAW", key="keep_label",
                             disabled=kept is not None)  # fmt: skip
        if b.form_submit_button("Keep for comparison", disabled=kept is not None,
                                width="stretch"):  # fmt: skip
            ss.runs.append(engine.keep_run(ws, ss.calib, label or ""))
            st.rerun()
    if kept is not None:
        st.caption(f"Kept as “{kept['label']}”. See the Compare tab.")


with tab_cal:
    render_calibration()

# ─── Unknowns ─────────────────────────────────────────────────────────────────


def render_unknowns() -> None:
    """Tab body (a function so an early return only ends this tab)."""
    st.subheader("Quantify unknown samples")
    if not ss.calib:
        st.info("Calibrate first, in **3 Calibration**.")
    else:
        st.markdown(
            "Photograph the unknowns **with their own blank**, under the same conditions as "
            "the calibration. The same ROI is used. c = (A − intercept) / slope."
        )
        # The ROI the calibration was computed with, not the one selected since.
        roi_cal = ss.calib["params"]["roi_viewer_xywh"]
        roi_cal = tuple(roi_cal) if roi_cal else None
        if stale_reasons(meta):
            st.warning("The calibration is out of date (see **3 Calibration**); unknowns "
                       "are quantified with it as it was computed.")  # fmt: skip
        c1, c2, c3 = st.columns(3)
        ub = c1.file_uploader("Blank", key="unk_blank")
        uu = c2.file_uploader("Unknown samples", accept_multiple_files=True, key="unk_samples")
        ud = c3.file_uploader("Dark frame (optional)", key="unk_dark")
        if ss.calib.get("dark") and not ud:
            st.warning("The calibration was dark-corrected; add a dark frame taken with the "
                       "unknowns, or their absorbances are not comparable.")  # fmt: skip
        elif ud and not ss.calib.get("dark"):
            st.warning("The calibration had no dark frame; subtracting one here makes the "
                       "unknowns not comparable with it.")  # fmt: skip
        if ub and uu and st.button("Quantify", type="primary"):
            dark_up = [(f"dark__{ud.name}", ud.getbuffer().tobytes())] if ud else []
            bpath, *upaths = ws.save_unknowns(
                [(f"blank__{ub.name}", ub.getbuffer().tobytes())]
                + [(u.name, u.getbuffer().tobytes()) for u in uu]
                + dark_up
            )
            dpath = upaths.pop() if ud else None
            fit_df = ss.calib["res"]["fit"]
            with st.spinner("Reading images…"):
                try:
                    ss.unk = engine.predict_unknowns(
                        ws, bpath, upaths, roi_cal, fit_df, ss.calib["format"], dpath,
                        ss.calib.get("clip_black", True),
                    )  # fmt: skip
                    ss.unk_manifest = ss.calib.get("manifest_sha256")
                    names = [ub.name, *(u.name for u in uu), *([ud.name] if ud else [])]
                    ss.unk_files = engine.file_record([bpath, *upaths, *([dpath] if dpath else [])],
                                                      names)  # fmt: skip
                except engine.read_errors() as exc:
                    ss.unk = None
                    st.error(str(exc))
        if ss.get("unk") is not None and not ss.unk.empty:
            u = ss.unk
            for w in u.attrs.get("warnings", []):
                st.warning(w)
            ch = st.selectbox("Channel", order_channels(u["channel"].unique().tolist()))
            view = u[u["channel"] == ch].drop(columns="channel")
            st.dataframe(
                view, hide_index=True, width="stretch",
                column_config={
                    "conc_um": st.column_config.NumberColumn("c (µM)", format="%.4g"),
                    "conc_sd_um": st.column_config.NumberColumn("± s (µM)", format="%.2g"),
                    "absorbance": st.column_config.NumberColumn("A", format="%.4f"),
                    "lod": st.column_config.NumberColumn("LOD", format="%.3g"),
                    "loq": st.column_config.NumberColumn("LOQ", format="%.3g"),
                },
            )  # fmt: skip
            st.caption("± s: standard deviation of a concentration read from the calibration "
                       "line (one reading; includes the uncertainty of slope and intercept and "
                       "grows away from the centre of the standards). Flags: outside the "
                       "fitted standards, below LOD or LOQ.")  # fmt: skip
            fit_used = ss.calib["res"]["fit"]
            fit_used = fit_used[fit_used["channel"].isin(u["channel"].unique())]
            st.download_button(
                "Download (CSV)",
                engine.provenance_csv(u, {
                    "export": "unknowns",
                    "calibration_manifest_sha256": ss.calib.get("manifest_sha256"),
                    "calibration_parameters": ss.calib.get("params"),
                    "roi_viewer_xywh": list(roi_cal) if roi_cal else None,
                    "fit_used": fit_used.to_dict(orient="records"),
                    "files": ss.get("unk_files", []),
                }),
                "unknowns.csv",
            )  # fmt: skip


with tab_unk:
    render_unknowns()

# ─── Forward model ────────────────────────────────────────────────────────────


def render_forward_model() -> None:
    """Tab body (a function so an early return only ends this tab)."""
    st.subheader("Spectral forward model")
    st.markdown("Predicts what each camera channel should measure:")
    st.latex(
        r"I_\mathrm{ch}(c)=\int_{400}^{700} \varphi(\lambda)\,T_\mathrm{ch}(\lambda)\,"
        r"10^{-\varepsilon(\lambda)\,c\,l}\,d\lambda"
    )
    st.latex(r"A_\mathrm{ch}=-\log_{10}\frac{I_\mathrm{ch}(c)}{I_\mathrm{ch}(0)}")
    st.markdown(
        "φ is the illuminant, T the channel sensitivity and ε the analyte's molar "
        "absorptivity, integrated over 400–700 nm. Departures from linearity come from the "
        "finite channel bandwidth, not from the chemistry."
    )
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Illuminant φ(λ)**")
        il_mode = st.radio("Source", ["CIE D65 (built-in)", "Upload spectrum"], key="il_mode")
        illum = None
        src = {}  # provenance of the three spectra, for the CSV exports
        if il_mode.startswith("CIE"):
            illum = forward.load_d65()
            src["illuminant"] = "CIE D65 (built-in)"
        else:
            f_il = st.file_uploader(
                "Illuminant CSV", type=["csv", "txt"],
                help="Columns: wavelength (nm), intensity — or wavelength, dark, light "
                "(spectrometer export; φ = light − dark).",
            )  # fmt: skip
            if f_il:
                illum = forward.load_illuminant(f_il)
                src["illuminant"] = upload_record(f_il)
    with c2:
        st.markdown("**Camera sensitivity T(λ)**")
        cam_mode = st.radio("Source", ["Tominaga et al. 2021", "Upload curves"], key="cam_mode")
        sens = None
        if cam_mode.startswith("Tominaga"):
            dev = st.selectbox("Device", forward.tominaga_devices(),
                               help="average_all = mean of all measured phones.")  # fmt: skip
            sens = forward.load_tominaga(dev)
            src["camera_sensitivity"] = f"Tominaga et al. 2021, {dev}"
        else:
            f_s = st.file_uploader("Sensitivity CSV", type=["csv", "txt"],
                                   help="Columns: wavelength (nm), R, G, B.")  # fmt: skip
            if f_s:
                sens = forward.load_sensitivity_csv(f_s)
                src["camera_sensitivity"] = upload_record(f_s)
    with c3:
        st.markdown("**Analyte ε(λ)** from UV-Vis")
        f_uv = st.file_uploader(
            "UV-Vis CSV (one per replicate)", type=["csv", "txt"], accept_multiple_files=True,
            help="Column 1 wavelength (nm); optional blank column; then one absorbance column "
            "per standard with the concentration in the header, e.g. `125uM`, `FC_62.5µM`.",
        )  # fmt: skip
        # No default: ε scales as 1/path, and a wrong guess (1 cm for a 2 mm cuvette)
        # silently makes ε five times too small.
        path_cm = st.number_input(
            "Cuvette path length (cm)", min_value=0.001, max_value=10.0, value=None,
            format="%.3f", placeholder="e.g. 0.2",
            help="Required: ε scales as 1/path. A 2 mm cuvette is 0.2 cm.",
        )  # fmt: skip
        eps_max = st.number_input("Use standards up to (µM) for ε", 0.0, 1e6, 1000.0)
        eps = None
        if f_uv and path_cm is None:
            st.warning("Enter the UV-Vis cuvette path length to compute ε.")
        elif f_uv:
            try:
                lam, e_mean, _e_sd = forward.load_uvvis(f_uv, path_cm, eps_max)
                eps = (lam, e_mean)
                src["uvvis"] = [upload_record(f) for f in f_uv]
                src["uvvis_path_cm"] = path_cm
                src["epsilon_standards_up_to_um"] = eps_max
                vis = (lam >= 400) & (lam <= 700)  # the range the model integrates
                if vis.any():
                    i_pk = np.nanargmax(np.where(vis, e_mean, -np.inf))
                    st.caption(f"Visible ε max = {e_mean[i_pk]:.4g} M⁻¹ cm⁻¹ at "
                               f"{lam[i_pk]:.0f} nm")  # fmt: skip
                else:
                    st.error("The UV-Vis spectra do not cover 400–700 nm.")
            except ValueError as exc:
                st.error(str(exc))

    if illum is None or sens is None or eps is None:
        st.info("Provide the three spectra to run the model.")
    else:
        spec = forward.spectra_table(illum, sens, eps).melt(
            "wavelength_nm", var_name="Spectrum", value_name="Normalised"
        )
        sp_dom = ["Illuminant φ", "Camera R", "Camera G", "Camera B", "Analyte ε"]
        sp_rng = [theme.ORANGE, *(theme.channel_color(c) for c in "RGB"), theme.TEXT]
        show_chart(
            alt.Chart(spec).mark_line(strokeWidth=2).encode(
                x=alt.X("wavelength_nm:Q", title="Wavelength (nm)", scale=alt.Scale(domain=[400, 700])),
                y=alt.Y("Normalised:Q", title="Normalised to peak"),
                color=alt.Color("Spectrum:N", scale=alt.Scale(domain=sp_dom, range=sp_rng)),
                strokeDash=alt.condition("datum.Spectrum == 'Analyte ε'", alt.value([6, 3]),
                                         alt.value([1, 0])),
                tooltip=["Spectrum", alt.Tooltip("wavelength_nm:Q", title="λ (nm)"),
                         alt.Tooltip("Normalised:Q", format=".3f")],
            ).properties(height=300).interactive()
        )  # fmt: skip

        st.markdown("**Effective optical path l<sub>cam</sub>**", unsafe_allow_html=True)
        # The sensitivities are of raw sensor channels; sRGB values have been through white
        # balance, a colour matrix and a tone curve, so they are not comparable with the model.
        raw_calib = bool(ss.calib) and ss.calib.get("format") == "RAW"
        if ss.calib and not raw_calib:
            st.info(f"The calibration is {ss.calib['format']}, not RAW. The model predicts raw "
                    "sensor channels, so it is not compared with this calibration: no l_cam "
                    "fit, no measured points, no inversion.")  # fmt: skip
        l_opts = ["Fit to the calibration", "Set by hand"] if raw_calib else ["Set by hand"]
        l_mode = st.radio("l_cam", l_opts, horizontal=True, label_visibility="collapsed")
        emp = None
        if raw_calib:
            emp = forward.calibration_for_model(ss.calib["res"]["calibration"])
        if l_mode.startswith("Fit"):
            a, b, c = st.columns(3)
            fit_opts = [ch for ch in MODEL_CHANNELS if ch in set(emp["channel"])]
            main = {"G1": "G"}.get(ss.calib.get("highlight", "B"), ss.calib.get("highlight"))
            fit_ch = a.selectbox(
                "Fit channel", fit_opts,
                index=fit_opts.index(main) if main in fit_opts else 0,
                help="Use the channel that absorbs most: its slope pins l_cam best.",
            )  # fmt: skip
            fit_lo = b.number_input("From (µM)", 0.0, value=0.0)
            fit_hi = c.number_input("To (µM)", 0.0, value=float(
                ss.calib["res"]["fit"]["max_fit_conc"].median()))  # fmt: skip
            try:
                l_cam, emp_slope = forward.fit_l_cam(
                    emp, forward._to_grid(*illum), forward._sens_to_grid(*sens),
                    forward._to_grid(*eps), fit_ch, fit_hi, fit_lo,
                )  # fmt: skip
                st.caption(f"Fitted l_cam = {l_cam:.4g} cm (matches the measured {fit_ch} slope "
                           f"{emp_slope * 1e-6:.4g} µM⁻¹ through the origin).")  # fmt: skip
                src["l_cam"] = {"cm": float(l_cam), "fitted_to": fit_ch,
                                "range_um": [fit_lo, fit_hi]}  # fmt: skip
                # fit_l_cam searches 10^-2.3 … 10^1.3 cm; a result on either edge is a
                # failed fit, typically a channel the analyte barely absorbs in.
                if not 10**-2.3 * 1.02 < l_cam < 10**1.3 / 1.02:
                    st.warning(
                        f"l_cam hit the edge of the search range ({l_cam:.3g} cm): the "
                        f"{fit_ch} channel does not constrain the path. Pick a channel the "
                        "analyte absorbs strongly in, or set l_cam by hand."
                    )
            except ValueError as exc:
                st.error(str(exc))
                return
        else:
            l_cam = st.number_input("l_cam (cm)", 0.001, 50.0, 1.0, format="%.4f")
            src["l_cam"] = {"cm": float(l_cam), "set_by_hand": True}

        c_top = float(emp["concentration_um"].max()) if emp is not None else 1000.0
        c_grid = np.unique(np.concatenate([np.linspace(0, c_top, 200),
                                           np.logspace(-1, np.log10(c_top), 200)]))  # fmt: skip
        pred = forward.model_curves(c_grid, illum, sens, eps, l_cam)
        shown = st.multiselect("Channels", DISPLAY_CHANNELS, default=["R", "G", "B"], key="fwd_ch",
                               format_func=lambda ch: engine.RATIO_LABELS.get(ch, ch))  # fmt: skip
        logx_f = st.toggle("Log concentration axis", True, key="fwd_log")
        xs = alt.X("concentration_um:Q", title="Concentration (µM)",
                   scale=alt.Scale(type="log") if logx_f else alt.Scale(domainMin=0))  # fmt: skip
        cs = color_scale(shown)
        pv = pred[pred["channel"].isin(shown)]
        if logx_f:
            pv = pv[pv["concentration_um"] > 0]
        layers = [alt.Chart(pv).mark_line(strokeWidth=2).encode(
            x=xs, y=alt.Y("absorbance:Q", title="Absorbance"),
            color=alt.Color("channel:N", scale=cs, legend=channel_legend()),
            tooltip=["channel", alt.Tooltip("concentration_um:Q", format=".4g"),
                     alt.Tooltip("absorbance:Q", format=".4f")])]  # fmt: skip
        if emp is not None:
            ev = emp[emp["channel"].isin(shown)]
            layers.append(alt.Chart(ev).mark_point(size=70, filled=True).encode(
                x=xs, y="absorbance_mean:Q", color=alt.Color("channel:N", scale=cs),
                tooltip=["channel", alt.Tooltip("concentration_um:Q", format=".4g"),
                         alt.Tooltip("absorbance_mean:Q", title="measured A", format=".4f")]))  # fmt: skip
        show_chart(alt.layer(*layers).properties(height=420).interactive())
        st.caption("Lines: forward model. Points: measured calibration (G = mean of the two "
                   "Bayer greens for RAW data).")  # fmt: skip
        st.download_button("Model predictions (CSV)",
                           engine.provenance_csv(pred, {"export": "forward_model", **src}),
                           "forward_model.csv")  # fmt: skip

        if emp is not None:
            render_inversion(emp, pred, ss.calib["res"]["fit"], src)


def upload_record(f) -> dict:
    """{file, sha256} of an uploaded file, for export provenance."""
    import hashlib

    return {"file": f.name, "sha256": hashlib.sha256(f.getvalue()).hexdigest()}


def render_inversion(emp: pd.DataFrame, pred: pd.DataFrame, fit: pd.DataFrame, src: dict) -> None:
    """Linearisation by forward-model inversion (manuscript Eq. 19)."""
    st.markdown("**Linearisation by model inversion**")
    st.markdown(
        "Each measured absorbance is mapped back to the concentration at which the model "
        "predicts it. This removes the curvature caused by the finite channel bandwidth. "
        "It does not remove a component common to all channels; combine it with a ratio "
        "channel for that."
    )
    opts = [ch for ch in DISPLAY_CHANNELS if ch in set(emp["channel"])]
    chans = st.multiselect(
        "Channels to linearise", opts, default=[c for c in ("B", "BdivG") if c in opts] or opts[:1],
        format_func=lambda ch: engine.RATIO_LABELS.get(ch, ch), key="inv_ch",
    )  # fmt: skip
    rows = []
    for ch in chans:
        e = emp[emp["channel"] == ch].sort_values("concentration_um")
        m = pred[pred["channel"] == ch].sort_values("concentration_um")
        c_true = e["concentration_um"].to_numpy(float)
        a_obs = e["absorbance_mean"].to_numpy(float)
        # Uncorrected retrieval: straight line through the origin fitted on the linear
        # range found by the calibration (500 µM when this channel was not fitted).
        fr = fit[fit["channel"] == ch]
        lin_max = float(fr["max_fit_conc"].iloc[0]) if len(fr) else 500.0
        k = c_true <= lin_max
        slope = float(np.dot(c_true[k], a_obs[k]) / np.dot(c_true[k], c_true[k]))
        c_corr = forward.invert(a_obs, m["concentration_um"].to_numpy(), m["absorbance"].to_numpy())
        for ct, a, cl, cc in zip(c_true, a_obs, a_obs / slope, c_corr):
            rows.append({"channel": ch, "c_nominal_um": ct, "absorbance": a,
                         "c_linear_um": cl, "c_model_um": cc})  # fmt: skip
    if not rows:
        return
    df = pd.DataFrame(rows)
    long = df.melt(["channel", "c_nominal_um"], ["c_linear_um", "c_model_um"],
                   var_name="Retrieval", value_name="c_retrieved_um")  # fmt: skip
    long["Retrieval"] = long["Retrieval"].map(
        {"c_linear_um": "linear calibration", "c_model_um": "model inversion"}
    )
    long = long[(long["c_nominal_um"] > 0) & (long["c_retrieved_um"] > 0)]
    lo, hi = long["c_nominal_um"].min() * 0.5, long["c_nominal_um"].max() * 2
    ideal = pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})
    xs = alt.X("c_nominal_um:Q", title="Nominal concentration (µM)", scale=alt.Scale(type="log"))
    ys = alt.Y("c_retrieved_um:Q", title="Retrieved concentration (µM)",
               scale=alt.Scale(type="log"))  # fmt: skip
    cs = color_scale(chans)
    one = (
        alt.Chart(ideal)
        .mark_line(strokeDash=[4, 4], color=theme.GREY_DARK)
        .encode(x="x:Q", y="y:Q")
    )
    pts = alt.Chart(long).mark_point(size=80, strokeWidth=2).encode(
        x=xs, y=ys, color=alt.Color("channel:N", scale=cs, legend=channel_legend()),
        shape=alt.Shape("Retrieval:N", scale=alt.Scale(range=["circle", "square"])),
        fill=alt.condition("datum.Retrieval == 'model inversion'",
                           alt.Color("channel:N", scale=cs), alt.value("transparent")),
        tooltip=["channel", "Retrieval", alt.Tooltip("c_nominal_um:Q", format=".4g"),
                 alt.Tooltip("c_retrieved_um:Q", format=".4g")],
    )  # fmt: skip
    show_chart(alt.layer(one, pts).properties(height=420).interactive())
    st.caption("Dashed line: 1:1. Open circles: linear calibration through the origin. "
               "Filled squares: forward-model inversion.")  # fmt: skip
    st.dataframe(df, hide_index=True, width="stretch")
    record = {
        "export": "model_inversion",
        **src,
        "calibration_manifest_sha256": ss.calib.get("manifest_sha256"),
        "calibration_parameters": ss.calib.get("params"),
    }
    st.download_button("Linearised retrieval (CSV)", engine.provenance_csv(df, record),
                       "model_inversion.csv")  # fmt: skip


with tab_fwd:
    render_forward_model()

# ─── Compare ──────────────────────────────────────────────────────────────────


def render_compare() -> None:
    """Kept calibrations side by side: one channel, fit numbers and curves."""
    st.subheader("Compare calibrations")
    if not ss.runs:
        st.info(
            "Keep calibrations from **3 Calibration** (Keep for comparison) to compare them "
            "here, for example LED against daylight, or RAW against JPEG of the same series."
        )
        return
    labels = [r["label"] for r in ss.runs]
    if len(set(labels)) < len(labels):  # names must tell the runs apart on the chart
        for r in ss.runs:
            r["label"] = f"{r['label']} ({r['id']})" if labels.count(r["label"]) > 1 else r["label"]
        labels = [r["label"] for r in ss.runs]
    a, b = st.columns([3, 1])
    # A run kept since the last visit joins the selection; removed runs leave it.
    if "cmp_runs" in ss:
        known = ss.get("cmp_known", [])
        ss.cmp_runs = [x for x in ss.cmp_runs if x in labels] + [
            x for x in labels if x not in known
        ]
    ss.cmp_known = labels
    pick = a.multiselect("Calibrations", labels, key="cmp_runs",
                         default=None if "cmp_runs" in ss else labels)  # fmt: skip
    runs = [r for r in ss.runs if r["label"] in pick]
    chans = order_channels(sorted({c for r in runs for c in r["fit"]["channel"]}))
    if not runs or not chans:
        return
    default = "B" if "B" in chans else chans[0]
    ch = b.selectbox("Channel", chans, index=chans.index(default), key="cmp_ch",
                     format_func=lambda c: engine.RATIO_LABELS.get(c, c))  # fmt: skip
    table = engine.compare_runs(runs, ch)
    if table.empty:
        st.info(f"None of these calibrations has channel {ch}.")
        return
    table = table.dropna(axis=1, how="all")  # e.g. no blank-based LOD without blank replicates
    st.dataframe(
        table, hide_index=True, width="stretch",
        column_config={
            "slope": st.column_config.NumberColumn("Slope (µM⁻¹)", format="%.4e"),
            "slope_ci95": st.column_config.NumberColumn("± 95% CI", format="%.2e"),
            "intercept": st.column_config.NumberColumn(format="%.4f"),
            "r2": st.column_config.NumberColumn("R²", format="%.4f"),
            "lod": st.column_config.NumberColumn("LOD (µM)", format="%.3g"),
            "loq": st.column_config.NumberColumn("LOQ (µM)", format="%.3g"),
            "lod_blank": st.column_config.NumberColumn("LOD, blanks (µM)", format="%.3g"),
            "min_fit_conc": st.column_config.NumberColumn("Fit from (µM)", format="%.4g"),
            "max_fit_conc": st.column_config.NumberColumn("Fit to (µM)", format="%.4g"),
            "n_fit_points": st.column_config.NumberColumn("n"),
        },
    )  # fmt: skip
    if len({r["format"] for r in runs}) > 1:
        st.caption("These calibrations come from different image formats. Their absorbances "
                   "are on different scales: compare LOD, LOQ and linear range, not slopes.")  # fmt: skip
    pts, lines = [], []
    for r in runs:
        c = r["calibration"][r["calibration"]["channel"] == ch].assign(run=r["label"])
        pts.append(c)
        f = r["fit"][r["fit"]["channel"] == ch]
        if len(f):
            f = f.iloc[0]
            xs = np.linspace(0, f.max_fit_conc, 50)
            lines.append(pd.DataFrame({"concentration_um": xs, "run": r["label"],
                                       "fit": f.slope * xs + f.intercept}))  # fmt: skip
    pts = pd.concat(pts)
    rs = alt.Scale(domain=[r["label"] for r in runs],
                   range=[theme.SERIES[i % len(theme.SERIES)] for i in range(len(runs))])  # fmt: skip
    xenc = alt.X("concentration_um:Q", title="Concentration (µM)", scale=alt.Scale(domainMin=0))
    layers = [
        alt.Chart(pts).mark_point(size=70, filled=True).encode(
            x=xenc, y=alt.Y("absorbance_mean:Q", title=f"Absorbance ({ch})"),
            color=alt.Color("run:N", scale=rs, title="Calibration"),
            shape=alt.Shape("run:N", title="Calibration"),
            tooltip=["run", alt.Tooltip("concentration_um:Q", format=".4g"),
                     alt.Tooltip("absorbance_mean:Q", format=".4f")],
        )
    ]  # fmt: skip
    if lines:
        layers.insert(0, alt.Chart(pd.concat(lines)).mark_line(strokeDash=[6, 3]).encode(
            x=xenc, y="fit:Q", color=alt.Color("run:N", scale=rs)))  # fmt: skip
    show_chart(alt.layer(*layers).properties(height=420).interactive())
    st.caption("Points: mean absorbance per standard. Dashed lines: the fit of each "
               "calibration over its own linear range.")  # fmt: skip
    record = {
        "export": "comparison",
        "channel": ch,
        "runs": [{"label": r["label"], "calibration_manifest_sha256": r["manifest_sha256"],
                  "calibration_parameters": r["params"]} for r in runs],
    }  # fmt: skip
    c1, c2 = st.columns([1, 3])
    c1.download_button("Comparison (CSV)", engine.provenance_csv(table, record),
                       "imagelab_comparison.csv")  # fmt: skip
    drop = c2.selectbox("Remove a kept calibration", ["—", *labels], key="cmp_drop")
    if drop != "—" and c2.button("Remove"):
        ss.runs = [r for r in ss.runs if r["label"] != drop]
        del ss["cmp_drop"]
        st.rerun()


with tab_cmp:
    render_compare()

# ─── About ────────────────────────────────────────────────────────────────────


def render_about() -> None:
    """Tab body (a function so an early return only ends this tab)."""
    st.subheader("About image-lab")
    st.markdown(
        f"""
**Version:** {__version__}

**Calculation core:** `{VENDORED_FROM}`

**Please cite** the publication this software accompanies *(reference to be added on
acceptance)*.

**Bundled data — cite when you use them**

- Camera spectral sensitivities: {forward.TOMINAGA_CITATION}
- {forward.D65_CITATION}

Licensed under the Apache License 2.0. Every calculation runs locally in this
session; uploaded images are kept in a temporary folder and deleted with *Start over*.
"""
    )


with tab_about:
    render_about()

with cfg_save_box:
    meta_now = current_meta()
    st.download_button(
        "Save configuration",
        engine.config_yaml(ws, meta_now, {
            **form_settings(engine.calibration_format(meta_now)),
            "roi_viewer_xywh": list(ss.roi) if ss.roi else None,
            "roi_source": ss.roi_source,
        }),
        "imagelab_config.yaml",
        mime="application/x-yaml",
        disabled=meta_now.empty,
    )  # fmt: skip

with status_box:
    meta_s = meta_now
    n_img = int((meta_s["role"] != "exclude").sum()) if not meta_s.empty else 0
    n_sets = meta_s["set"].nunique() if n_img else 0
    img_txt = (f"{n_img} images in {n_sets} set{'s' if n_sets != 1 else ''}" if n_img
               else "none uploaded")  # fmt: skip
    roi_txt = "whole image" if ss.roi is None else "x {}, y {}, w {}, h {}".format(*ss.roi)
    if not ss.calib:
        cal_txt = "not calibrated"
    elif stale_reasons(meta_s):
        cal_txt = "calibrated, **out of date**"
    else:
        cal_txt = "calibrated"
    lines = [f"**Images:** {img_txt}", f"**ROI:** {roi_txt}  \n_{ss.roi_source}_",
             f"**Calibration:** {cal_txt}"]  # fmt: skip
    if ss.runs:
        lines.append(f"**Kept for comparison:** {len(ss.runs)}")
    st.markdown("\n\n".join(lines))
