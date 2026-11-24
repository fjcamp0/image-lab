"""
Calculation core of image-lab: image reading, ROI geometry, Beer-Lambert
absorbance, regression statistics and calibration plots.

Derived from doctor-mirabilis/raw-image-analysis/core at commit 8a9bd26, the
code that produced the figures of the accompanying publication. That reference
is left untouched; the fixes below exist only here (REVIEW.md, phases 1 and 2):

- fitting.auto_fit_mask: the automatic linear range starts from the full set
  and drops points only while Mandel's curvature test is significant (the
  reference always dropped the highest point and maximised R²).
- fitting.t95: exact table to 30 dof, rounded to the lower tabulated dof
  above that (the reference rounded up, giving anti-conservative intervals).
- images: 16-bit TIFF read at full depth; greyscale, palette and 16-bit PNG
  rejected instead of silently converted; the ROI must fit inside every image;
  per-channel SD, median, pixel count and clipped fractions next to the mean.
- calibration.process_set: carries those descriptors into every row and logs
  clipped ROIs; write_summary states the real file format and the range rule.

Phase 2:

- fitting.regression_stats: LOD/LOQ use |slope| (falling channels such as R/G
  no longer give NaN) and return x̄, ȳ, Sxx; fitting.predict_sd gives the
  standard inverse-prediction SD; fitting.blank_lod adds LOD/LOQ from blank
  replicates pooled within sets.
- fitting.linfit_zero: R² through the origin is uncentred (could go negative).
- calibration.process_set: several blanks per set are averaged (the reference
  took the first) and each gets 'blank' rows for the blank-based LOD; files
  named dark_* are subtracted as dark frames; every row has a 'role'; the
  concentration grouping tolerance is a parameter (image-lab passes 1 %, the
  reference merges within 6 % silently). Opt-in clip_black=False keeps RAW
  pixels below the black level in the mean.
- calibration.build_calibration_table: images of one concentration within a set
  are averaged before the sets (n_replicates = sets, n_images = images); SD is
  NaN, not 0, with one set.
- calibration.fit_channels: min_fit_conc and the blank-based limits.
- images.read_rgb / probe_dims: EXIF orientation applied, as viewers do.

Phase 4:

- plotting.CHANNEL_COLORS: GmB, BdivG and L in BCMaterials tones (the reference
  used Flat UI purple, orange and grey). R, G1, G2, G and B are unchanged, so
  the channel colours still match the publication. Figures only; no number
  changes.

Dark frames and clip_black=False are off unless chosen, and the paper's file
names merge identically at 1 % (7,812 / 7.8 / 7.8125 µM), so parity holds.

With an explicit linear range and in-bounds 8-bit or RAW input the results are
identical to the reference; tests/test_parity.py checks exactly that.
"""

VENDORED_FROM = "doctor-mirabilis/raw-image-analysis/core@8a9bd26 + image-lab fixes (phases 1, 2 and 4)"
