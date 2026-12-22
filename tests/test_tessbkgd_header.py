"""The cleaned product must write without astropy header complaints."""

from __future__ import annotations

import warnings

from astropy.io.fits.verify import VerifyWarning

from conftest import make_synthetic_tpf
from tessbkgd import subtract_background


def test_cleaned_tpf_writes_without_verify_warning(tmp_path) -> None:
    tpf = make_synthetic_tpf(n_raw=60).tpf
    with warnings.catch_warnings():
        warnings.simplefilter("error", VerifyWarning)
        clean = subtract_background(tpf)
        clean.to_fits(tmp_path / "clean.fits", overwrite=True)
    assert "TBTPOVER" in clean.hdu[1].header
