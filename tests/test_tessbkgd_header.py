"""The cleaned product must write without astropy header complaints."""

from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest
from astropy.io import fits
from astropy.io.fits.verify import VerifyWarning

from conftest import make_synthetic_tpf
from tessbkgd import subtract_background
from tessbkgd.masking import cap_order_to_target_support
from tessbkgd.tessbkgd import _write_tessbkgd_header_cards


def test_cleaned_tpf_writes_without_verify_warning(tmp_path) -> None:
    tpf = make_synthetic_tpf(n_raw=60).tpf
    with warnings.catch_warnings():
        warnings.simplefilter("error", VerifyWarning)
        clean = subtract_background(tpf)
        clean.to_fits(tmp_path / "clean.fits", overwrite=True)
    assert "TBTPOVER" in clean.hdu[1].header


@pytest.fixture(scope="module")
def diagnostics():
    tpf = make_synthetic_tpf(n_raw=60).tpf
    return subtract_background(tpf, return_diagnostics=True)[1]


# A star outside the sky, and one with little sky on one side: the two cap notes.
@pytest.mark.parametrize("target", [(0.0, 0.0), (1.0, 5.0)])
@pytest.mark.parametrize(
    "reason", ["smoother returned non-finite values", "fewer than 50 usable cadences"]
)
def test_capped_order_and_skipped_prior_cards_fit(diagnostics, target, reason) -> None:
    _, note = cap_order_to_target_support((2, 2), np.ones((10, 10), bool), target)
    assert note is not None
    temporal = dataclasses.replace(diagnostics.temporal, applied=False, reason=reason)
    diag = dataclasses.replace(diagnostics, order_cap_note=note, temporal=temporal)
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU()])
    with warnings.catch_warnings():
        warnings.simplefilter("error", VerifyWarning)
        _write_tessbkgd_header_cards(hdul, diag)
        hdul[1].header.tostring()
    assert hdul[1].header["TBORDCAP"] == note[:60]
    assert hdul[1].header["TBTPNOTE"] == reason
