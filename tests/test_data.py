"""test_data.py — bundled spectral data load and are physically sane."""

from __future__ import annotations

import numpy as np

from imagelab import forward


def test_tominaga_database_complete():
    devices = forward.tominaga_devices()
    assert devices[0] == "average_all"
    assert len(devices) == 21  # 20 measured phones + their average
    for d in devices:
        wl, s = forward.load_tominaga(d)
        assert s.shape == (31, 3) and wl[0] == 400 and wl[-1] == 700
        assert np.all(s >= 0)


def test_d65_covers_visible():
    lam, phi = forward.load_d65()
    assert lam.min() <= 400 and lam.max() >= 700
    assert np.all(phi[(lam >= 400) & (lam <= 700)] > 0)
