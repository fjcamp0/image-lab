"""
report.py — the results of one calibration as an Excel workbook or an HTML report.

Both carry the same provenance as every other export (engine.provenance,
the SHA-256 of imagelab_manifest.yaml, every parameter and the hash of every
input file), so a table pasted into a manuscript can be traced back to the
images it came from.

Inputs:  the results folder of a calibration (CSVs, PNGs, imagelab_manifest.yaml),
         optionally the unknowns table and a ROI strip image.
Outputs: imagelab_results.xlsx (one sheet per table plus "provenance",
         "parameters" and "files") and imagelab_report.html (self-contained:
         figures and logos inlined as base64, no external requests).
"""

from __future__ import annotations

import base64
import html
import io
from pathlib import Path

import pandas as pd
import yaml

from . import engine, theme

FIGURES = [
    ("beer_lambert_plot.png", "Calibration per channel"),
    ("beer_lambert_linear_plot.png", "All channels, linear scale"),
    ("beer_lambert_log_plot.png", "All channels, log concentration"),
    ("residuals_plot.png", "Fit residuals"),
]


def _manifest(results: Path) -> dict:
    """The calibration's imagelab_manifest.yaml as a dict."""
    return yaml.safe_load((results / "imagelab_manifest.yaml").read_text("utf-8"))


def _flat(d: dict, prefix: str = "") -> list[tuple[str, str]]:
    """Nested dict → (dotted key, value) rows; lists of scalars joined, others as YAML."""
    out: list[tuple[str, str]] = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.extend(_flat(v, key + "."))
        elif isinstance(v, list) and all(not isinstance(x, (dict, list)) for x in v):
            out.append((key, ", ".join("" if x is None else str(x) for x in v)))
        elif isinstance(v, (dict, list)):
            out.append((key, yaml.safe_dump(v, sort_keys=False, allow_unicode=True).strip()))
        else:
            out.append((key, "" if v is None else str(v)))
    return out


def _tables(results: Path) -> dict[str, pd.DataFrame]:
    """The calibration CSVs by sheet name."""
    return {
        "fit": pd.read_csv(results / "fit_results.csv"),
        "calibration": pd.read_csv(results / "calibration_table.csv"),
        "absorbance": pd.read_csv(results / "absorbance_table.csv"),
        "residuals": pd.read_csv(results / "residuals.csv"),
    }


def excel_bytes(
    results: Path,
    manifest_sha256: str | None,
    unknowns: pd.DataFrame | None = None,
    extra: dict | None = None,
) -> bytes:
    """Workbook: provenance, parameters, files, warnings, then one sheet per table.

    extra goes into the provenance sheet too (e.g. the unknowns' files and hashes).
    """
    man = _manifest(results)
    prov = {k: v for k, v in man.items() if k not in ("parameters", "warnings", "files")}
    prov = {**engine.provenance(), "calibration": prov,
            "calibration_manifest_sha256": manifest_sha256, **(extra or {})}  # fmt: skip
    tables = _tables(results)
    # Staged names (blank_*, <c>uM_*) back to the names the user uploaded.
    names = {f["staged_as"]: f["file"] for f in man.get("files") or [] if f.get("staged_as")}
    tables["absorbance"]["filename"] = tables["absorbance"]["filename"].map(
        lambda n: names.get(n, n)
    )
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame(_flat(prov), columns=["key", "value"]).to_excel(
            xw, sheet_name="provenance", index=False
        )
        pd.DataFrame(_flat(man.get("parameters") or {}), columns=["parameter", "value"]).to_excel(
            xw, sheet_name="parameters", index=False
        )
        pd.DataFrame(man.get("files") or []).to_excel(xw, sheet_name="files", index=False)
        pd.DataFrame({"warning": man.get("warnings") or []}).to_excel(
            xw, sheet_name="warnings", index=False
        )
        for name, df in tables.items():
            df.to_excel(xw, sheet_name=name, index=False)
        if unknowns is not None and not unknowns.empty:
            unknowns.to_excel(xw, sheet_name="unknowns", index=False)
        for ws in xw.book.worksheets:  # readable column widths, header frozen
            ws.freeze_panes = "A2"
            for col in ws.columns:
                width = max(len(str(c.value or "")) for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(60, max(10, width + 2))
    return buf.getvalue()


def _png_uri(data: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def _table(df: pd.DataFrame, floatfmt: str = "{:.4g}") -> str:
    """DataFrame → escaped HTML table with compact numbers."""
    return df.to_html(
        index=False, na_rep="—", border=0, classes="tbl", escape=True,
        float_format=lambda v: floatfmt.format(v),
    )  # fmt: skip


CSS = f"""
:root {{ --blue:{theme.BLUE}; --light:{theme.LIGHT_BLUE}; --orange:{theme.ORANGE};
  --grey:{theme.GREY_DARK}; --line:{theme.GREY_MID}; --surface:{theme.GREY_LIGHT};
  --text:{theme.TEXT}; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #fff; color: var(--text);
  font: 15px/1.55 "Open Sans", "Segoe UI", Helvetica, Arial, sans-serif; }}
main {{ max-width: 1040px; margin: 0 auto; padding: 32px 16px 64px; }}
h1, h2 {{ font-family: "Maven Pro", "Open Sans", sans-serif; font-weight: 700; }}
h1 {{ font-size: 31px; margin: 8px 0 4px; }}
h2 {{ font-size: 20px; margin: 40px 0 12px; padding-top: 16px; border-top: 1px solid var(--line); }}
p, li {{ max-width: 70ch; }}
.meta {{ color: var(--grey); font-size: 13px; }}
.logos {{ display: flex; gap: 24px; align-items: center; }}
.logos img {{ height: 48px; width: auto; }}
.figures {{ display: grid; gap: 24px; }}
.metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }}
.metric {{ background: var(--surface); border-radius: 6px; padding: 12px 14px; }}
.metric .k {{ color: var(--grey); font-size: 13px; }}
.metric .v {{ font-size: 22px; font-weight: 600; font-variant-numeric: tabular-nums; }}
.warn {{ border-left: 3px solid var(--orange); background: #FFF8EE; padding: 8px 12px;
  margin: 6px 0; max-width: 90ch; }}
.scroll {{ overflow-x: auto; }}
.tbl {{ border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }}
.tbl th {{ text-align: left; background: var(--surface); font-weight: 600; }}
.tbl th, .tbl td {{ padding: 4px 10px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
figure {{ margin: 0; }}
figure img {{ max-width: 100%; height: auto; }}
figcaption {{ color: var(--grey); font-size: 13px; }}
pre {{ background: var(--surface); padding: 12px; overflow-x: auto; font-size: 12px; }}
code {{ font-size: 12px; word-break: break-all; }}
@media print {{ h2 {{ break-before: auto; }} figure {{ break-inside: avoid; }} }}
"""


def html_report(
    results: Path,
    manifest_sha256: str | None,
    main_channel: str,
    unknowns: pd.DataFrame | None = None,
    strip_png: bytes | None = None,
    logos: list[Path] | None = None,
    extra: dict | None = None,
) -> str:
    """Self-contained HTML report of one calibration (and its unknowns, if any).

    extra is added to the provenance block at the end (e.g. the unknowns' files).
    """
    man = _manifest(results)
    params = man.get("parameters") or {}
    t = _tables(results)
    fit = t["fit"].set_index("channel")
    ch = main_channel if main_channel in fit.index else fit.index[0]
    f = fit.loc[ch]
    esc = html.escape
    parts = [
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width, initial-scale=1'>",
        "<title>image-lab calibration report</title>",
        f"<style>{CSS}</style></head><body><main>",
    ]
    if logos:
        imgs = "".join(f"<img src='{_png_uri(p.read_bytes())}' alt='{esc(p.stem)}'>" for p in logos)
        parts.append(f"<div class='logos'>{imgs}</div>")
    parts += [
        "<h1>Calibration report</h1>",
        (
            f"<p class='meta'>image-lab {esc(str(man.get('version')))}, calculation core "
            f"{esc(str(man.get('core')))}. Calibration computed "
            f"{esc(str(man.get('generated_at')))} (UTC). Manifest SHA-256: "
            f"<code>{esc(str(manifest_sha256))}</code>.</p>"
        ),
    ]
    if strip_png:
        parts.append(
            f"<figure><img src='{_png_uri(strip_png)}' alt='ROI of each standard'>"
            "<figcaption>The measurement region of each standard in the reference set, by "
            "concentration.</figcaption></figure>"
        )
    lod_note = (
        f" From blank replicates: LOD {f.lod_blank:.3g} µM, LOQ {f.loq_blank:.3g} µM."
        if pd.notna(f.get("lod_blank")) else ""
    )  # fmt: skip
    r2_label = "R² (uncentred)" if params.get("force_zero") else "R²"
    metrics = [
        (f"Slope ({ch}), µM⁻¹", f"{f.slope:.3e}"),
        (r2_label, f"{f.r2:.4f}"),
        ("LOD", f"{f.lod:.3g} µM"),
        ("LOQ", f"{f.loq:.3g} µM"),
        ("Linear up to", f"{f.max_fit_conc:.4g} µM"),
    ]
    parts.append(f"<h2>Result for channel {esc(ch)}</h2><div class='metrics'>")
    parts += [
        f"<div class='metric'><div class='k'>{esc(k)}</div><div class='v'>{esc(v)}</div></div>"
        for k, v in metrics
    ]
    parts.append("</div>")
    parts.append(
        f"<p>Slope ± {f.slope_ci95:.2e} µM⁻¹ (95 % CI); {int(f.n_fit_points)} concentrations "
        f"in the fit. LOD and LOQ from the regression residuals (ICH Q2).{esc(lod_note)} "
        f"Linear range rule: {esc(str(params.get('linear_range_rule')))} Image format: "
        f"{esc(str(params.get('image_format')))}.</p>"
    )
    warns = man.get("warnings") or []
    if warns:
        parts.append("<h2>Data-quality warnings</h2>")
        parts += [f"<div class='warn'>{esc(w)}</div>" for w in warns]
    parts.append("<h2>Fit results</h2><div class='scroll'>")
    parts.append(_table(t["fit"].drop(columns=["x_mean", "y_mean", "ss_xx"], errors="ignore")))
    parts.append("</div><h2>Figures</h2><div class='figures'>")
    for name, caption in FIGURES:
        p = results / name
        if p.exists():
            parts.append(
                f"<figure><img src='{_png_uri(p.read_bytes())}' alt='{esc(caption)}'>"
                f"<figcaption>{esc(caption)}</figcaption></figure>"
            )
    parts.append("</div><h2>Calibration table</h2><div class='scroll'>")
    parts.append(_table(t["calibration"]))
    parts.append("</div>")
    if unknowns is not None and not unknowns.empty:
        parts.append("<h2>Unknown samples</h2><div class='scroll'>")
        parts.append(_table(unknowns))
        parts.append("</div><p class='meta'>± s: SD of a concentration read from the "
                     "calibration line (one reading).</p>")  # fmt: skip
    parts.append("<h2>Parameters</h2><div class='scroll'>")
    parts.append(_table(pd.DataFrame(_flat(params), columns=["parameter", "value"])))
    parts.append("</div><h2>Input files</h2><div class='scroll'>")
    files = pd.DataFrame(man.get("files") or [])
    parts.append(_table(files) if not files.empty else "<p>None.</p>")
    parts.append("</div><h2>Manifest</h2><details><summary>imagelab_manifest.yaml</summary>")
    parts.append(f"<pre>{esc((results / 'imagelab_manifest.yaml').read_text('utf-8'))}</pre>")
    prov = yaml.safe_dump({**engine.provenance(), **(extra or {})}, sort_keys=False,
                          allow_unicode=True)  # fmt: skip
    parts.append(f"</details><p class='meta'>Report generated by:</p><pre>{esc(prov)}</pre>")
    parts.append("</main></body></html>")
    return "".join(parts)


def strip_png(tiles: list, labels: list[str]) -> bytes:
    """ROI tiles side by side with their labels underneath, as PNG (for the report)."""
    from PIL import Image, ImageDraw, ImageFont

    if not tiles:
        return b""
    tw, th = tiles[0].size
    gap, label_h = 6, 22
    out = Image.new("RGB", (len(tiles) * (tw + gap) - gap, th + label_h), "white")
    font_path = theme.FONT_DIR / "OpenSans-Regular.ttf"
    try:
        font = ImageFont.truetype(str(font_path), 13)
    except OSError:
        font = ImageFont.load_default()
    d = ImageDraw.Draw(out)
    for i, (tile, label) in enumerate(zip(tiles, labels)):
        x = i * (tw + gap)
        out.paste(tile.convert("RGB"), (x, 0))
        d.text((x + tw / 2, th + 3), label, fill=theme.GREY_DARK, font=font, anchor="ma")
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    return buf.getvalue()
