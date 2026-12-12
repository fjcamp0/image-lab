# image-lab

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25124560.svg)](https://doi.org/10.5281/zenodo.25124560)

Beer-Lambert colorimetry from camera images, with a Streamlit interface. You
photograph a blank and a series of standards, and image-lab gives you per-channel
absorbances, calibration lines with LOD and LOQ, and concentrations for unknown
samples. A spectral forward model compares the measurement with the response
predicted from the illuminant, the camera sensitivities and the analyte's UV-Vis
spectrum.

image-lab accompanies the article *Beyond RAW: The Beer-Lambert-Bayer Integral
and Channel-Ratio Correction in Smartphone Transmission Colorimetry*, accepted in
**ACS Measurement Science Au** (2026); see [How to cite](#how-to-cite). Its
calculation core is derived from the code that produced the figures of that
article ([beyond-raw-colorimetry](https://github.com/fjcamp0/beyond-raw-colorimetry)).
Run on the article's RAW images of ferricyanide (Zenodo deposit, LED sets 1–3,
ROI x = 180, y = 400, 700 × 1000 px), it gives the same pixel means and
absorbances as the article. `imagelab/core/__init__.py` lists every place where
the core now differs.

## Install

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra test        # creates .venv with the exact versions in uv.lock
```

`uv.lock` pins every dependency, so two installs from the same commit give the
same numbers. Without uv, `pip install -e ".[test]"` works too, but it resolves
the versions again.

LZW-compressed TIFFs also need `imagecodecs` (`uv pip install imagecodecs`).

## Run

Double-click the launcher for your system:

| System  | Launcher        |
|---------|-----------------|
| Windows | `start.bat`     |
| macOS   | `start.command` |
| Linux   | `start.sh` (or `./start.sh` in a terminal) |

If uv is missing, the launcher offers to install it from astral.sh. uv then
downloads a suitable Python and the versions pinned in `uv.lock`, so nothing
else has to be installed first. The first start takes a few minutes; later ones
a few seconds. Closing the terminal window stops the app.

On macOS, a launcher that came in a downloaded zip is blocked the first time:
right-click it, choose **Open**, and confirm.

From a terminal, the same thing is:

```bash
uv run streamlit run app.py
```

The app opens in the browser. Everything runs locally. Uploaded images go to a
temporary folder, and **Start over** deletes it.

## Workflow

1. **Images.** Upload one folder per replicate set: a blank plus the standards,
   photographed under the same conditions. Roles and concentrations are guessed
   from the file names (`Blank_IMG01.dng`, `Dark_IMG00.dng`, `125uM_IMG02.dng`,
   `7,8µM`, `2mM`). Check them in the table, or set several at once under *Set
   the role of several images at once*. Removing a file from an uploader removes
   it from the analysis. Damaged or unreadable files are flagged in the table.
2. **ROI.** Choose the measurement region: automatically, by hand, or the whole
   image. The automatic search assumes that the cuvette fills the frame.
3. **Calibration.** Set the linear range, the ratio channels and the main
   channel, then press **Run calibration**. If you change a setting, the ROI or
   the images after a run, the results are marked as out of date until you run
   it again. The zip download holds the CSVs, the figures, a Markdown summary
   and `imagelab_manifest.yaml`, which lists every input with its SHA-256 and
   every parameter used.
4. **Unknowns.** Upload a blank and the unknown samples, photographed in the
   same format and conditions as the standards.
5. **Forward model.** Provide the illuminant, the camera sensitivities and the
   UV-Vis spectra to predict the response and fit the effective optical path.
   This step needs RAW data.

### Saving a configuration

*Configuration* in the sidebar saves the roles, concentrations, ROI and
calibration settings as YAML, without the images. Loading it restores them.
Files are matched by set and name (`set1/125uM_IMG02.dng`). A file uploaded
after the configuration was loaded still takes its saved role. If an uploaded
file has a different SHA-256 from the one saved, the app warns you. A
calibration manifest (`imagelab_manifest.yaml`) can also be loaded as a
configuration.

## Input formats and limits

- **RAW** (DNG, CR2, NEF, ARW…) is read as linear sensor data, with the
  channels R, G1, G2 and B. Use RAW for quantitative work.
- **JPEG, PNG, TIFF and BMP** are linearised with the sRGB transfer function.
  JPEGs from phones also carry a tone curve and local processing that this
  does not undo, so their absorbance is not linear in concentration. The app
  shows a warning whenever JPEGs are loaded.
- 16-bit images are read at full depth from TIFF only. Greyscale, palette and
  16-bit PNG images are rejected with a message instead of being converted.
- All the images of one calibration must share a single format and bit depth.
  Unknowns must match that format too.

## Tests

```bash
uv run pytest -q
```

The synthetic tests check the calculations against images of known value and
need no data. The app tests drive the interface with Streamlit's `AppTest`. The
parity tests compare image-lab with the reference pipeline. They are skipped
unless two variables are set:

```bash
IMAGELAB_TEST_SETS="/data/led_set1:/data/led_set2:/data/led_set3" \
IMAGELAB_RIA_DIR="/path/to/raw-image-analysis" uv run pytest -q
```

Lint and format with `uv run ruff check .` and `uv run ruff format .`.

## How to cite

This software accompanies the following article. Please cite it if you use the code:

> Gajjala, R. K. R.; Bach, S.; Rodríguez Muiña, S.; Lakard, B.; Hihn, J.-Y.; del Campo, F. J.
> Beyond RAW: The Beer-Lambert-Bayer Integral and Channel-Ratio Correction in Smartphone
> Transmission Colorimetry. *ACS Measurement Science Au* **2026**, accepted for publication
> (in press). DOI to be added on publication.

The data behind the article (RAW and JPEG images, UV-Vis and illuminant spectra, and the
extracted tables) are on Zenodo: https://doi.org/10.5281/zenodo.23212497

```bibtex
@article{gajjala2026beyondraw,
  author  = {Gajjala, Rajendra Kumar Reddy and Bach, St{\'e}lina and
             Rodr{\'i}guez Mui{\~n}a, Stephania and Lakard, Boris and
             Hihn, Jean-Yves and del Campo, F. Javier},
  title   = {Beyond {RAW}: The {Beer-Lambert-Bayer} Integral and Channel-Ratio
             Correction in Smartphone Transmission Colorimetry},
  journal = {ACS Measurement Science Au},
  year    = {2026},
  note    = {Accepted for publication}
}
```

and, for the software itself:

```bibtex
@software{delcampo_imagelab_2026,
  author    = {del Campo, Francisco Javier},
  title     = {image-lab: Beer-Lambert colorimetry from camera images},
  year      = {2026},
  version   = {0.1.1},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25124561},
  url       = {https://github.com/fjcamp0/image-lab},
  license   = {Apache-2.0}
}
```

The software is archived on Zenodo: https://doi.org/10.5281/zenodo.25124560 (all versions; this DOI always resolves to the latest). Version 0.1.1 is https://doi.org/10.5281/zenodo.25124561.

## Data and licence

The bundled camera sensitivities are from Tominaga, Nishi and Ohtera, *Sensors*
2021, 21, 4985 (https://doi.org/10.3390/s21154985). The D65 illuminant is from
the CIE (https://doi.org/10.25039/CIE.DS.hjfjmt59, CC BY-SA 4.0). Cite both if
you use them.

The code is released under the Apache License 2.0 (`LICENSE`). The fonts in
`static/fonts/` are under the SIL Open Font License. The logos in `assets/`
are trademarks of their owners and are not covered by the Apache licence; see
`assets/README.md`.

## Funding

<p><img src="assets/funding/MICIU_Cofinanciado_AEI.png" alt="Logos of the Ministerio de Ciencia, Innovación y Universidades, Cofinanciado por la Unión Europea, and of the Agencia Estatal de Investigación" width="420"><br>
<sub>Grant PID2023-148218OB-C21 funded by MICIU/AEI/10.13039/501100011033 and by ERDF/EU.</sub></p>

The work behind image-lab and its paper was also funded by the IKUR Strategy, under the
collaboration agreement between the Ikerbasque Foundation and the University of the Basque
Country (UPV/EHU), on behalf of the Department of Education of the Basque Government; by the
European Union's Horizon Europe MSCA Doctoral Network (ECLECTIC project, Grant Agreement
101119951); and by the Basque Government's Elkartek programme (GREENCHIP project, KK-2026/00078;
PRISMA 2 project, KK-2026/00034).
