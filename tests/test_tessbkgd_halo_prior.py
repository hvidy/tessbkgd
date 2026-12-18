"""Halo-aware sky selection, order cap, sky_level and the temporal prior.

The main scene imitates a bright saturated star (a Pollux-like halo,
``A r**-alpha`` with A = 1.4e5 e/s and alpha = 2.44, on ~140 e/s of sky) in a tall
25-column cutout: valid columns 7-17, a saturated core with a bleed column, a slow
sky drift plus a fast exponential ramp at the start of the second orbit, and photon
plus read noise.  A neighbour's mask removes the middle of the stamp, so the only
sky pixels that are free of halo are a thin strip at the top and bottom, and
almost all of the pixels nearer the star are halo.  That is the situation in which
a fixed exclusion radius fails.
"""

from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
import pytest

from conftest import make_synthetic_tpf
from tessbkgd import (
    PixelQuality,
    estimate_background,
    subtract_background,
)
from tessbkgd.halo import fit_halo_profile
from tessbkgd.masking import NoSkyPixelsError, cap_order_to_target_support
from tessbkgd.temporal import smooth_coefficients

NY, NX, ROW0, COL0 = 221, 25, 110, 12
HALO_A, HALO_ALPHA, SKY0 = 1.4e5, 2.44, 140.0
N_CAD, DT, GAP = 300, 0.02, (140, 160)  # cadences, days, index range of the data gap
STRAYLIGHT = 2048


def make_scene(
    *, seed: int = 0, bad_rows: tuple[tuple[int, int], ...] = ((3, 69), (151, 217)),
    gradient: float = 1.0,
) -> dict:
    """Return the cube, the true sky cube and the metadata of the halo scene."""
    rng = np.random.default_rng(seed)
    t = 1.0 + DT * np.arange(N_CAD)
    t[GAP[1]:] += 0.5
    # Slow drift, plus a fast exponential ramp when the second orbit starts.
    ramp = np.where(
        np.arange(N_CAD) >= GAP[1], 25.0 * np.exp(-(t - t[GAP[1]]) / 0.12), 0.0
    )
    sky_t = SKY0 + 8.0 * np.sin(2.0 * np.pi * (t - 1.0) / 6.0) + ramp

    rr, cc = np.indices((NY, NX), dtype=float)
    r = np.hypot(rr - ROW0, cc - COL0)
    shape = 1.0 + gradient * (0.0005 * (rr - ROW0) + 0.002 * (cc - COL0))
    sky = sky_t[:, None, None] * shape[None]
    halo = HALO_A * (r**2 + 1.0) ** (-HALO_ALPHA / 2.0)
    star = halo + 5.0e6 * np.exp(-0.5 * r**2)  # saturated core (> 7.5e4 e/s)
    bleed = (np.abs(rr - ROW0) <= 12) & (cc == COL0)
    star = np.where(bleed, np.maximum(star, 1.0e5), star)
    mean = sky + star[None]
    sigma = np.sqrt(np.maximum(mean, 0.0) / 120.0 + (10.0 / 120.0) ** 2)
    cube = mean + rng.normal(size=mean.shape) * sigma

    pq = np.zeros((NY, NX), dtype=np.uint16)
    # Pixels that can never serve as sky (off the detector, or under a neighbour).
    for cols in (slice(0, 7), slice(18, NX)):
        pq[:, cols] |= np.uint16(PixelQuality.SMEAR_UNRESOLVED)
    for lo, hi in bad_rows:
        pq[lo : hi + 1] |= np.uint16(PixelQuality.SMEAR_UNRESOLVED)
    pq[bleed] |= np.uint16(PixelQuality.SAT_BLEED)
    return {
        "t": t, "cube": cube, "sky": sky, "pq": pq, "r": r, "ramp": ramp,
        "quality": np.zeros(N_CAD, dtype=np.int32),
    }


def halo_pixels(sc: dict) -> np.ndarray:
    """Valid pixels 10-45 px from the star: the ones the background must serve."""
    return (sc["pq"] == 0) & (sc["r"] >= 10.0) & (sc["r"] <= 45.0)


def fit(sc: dict, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimate_background(
            sc["cube"], pixel_quality=sc["pq"], time=sc["t"],
            quality=sc["quality"], return_diagnostics=True, **kw,
        )


def halo_bias(sc: dict, est) -> np.ndarray:
    """Background error (e/s), averaged over the halo pixels, per cadence."""
    err = np.asarray(est.bkg) - sc["sky"]
    return err[:, halo_pixels(sc)].mean(axis=1)


def hf_scatter(x: np.ndarray) -> float:
    """White-noise-equivalent scatter from first differences."""
    return float(np.std(np.diff(x)) / np.sqrt(2.0))


@pytest.fixture(scope="module")
def scene() -> dict:
    return make_scene()


@pytest.fixture(scope="module")
def runs(scene: dict) -> dict:
    return {
        "old": fit(scene, halo_aware=False, temporal_prior=False),
        "per_cadence": fit(scene, temporal_prior=False),
        "default": fit(scene),
    }


# ---------------------------------------------------------------- halo selection


def test_halo_fit_recovers_the_injected_halo(runs: dict) -> None:
    halo = runs["default"][1].halo
    assert halo is not None and halo.ok
    assert abs(halo.alpha - HALO_ALPHA) < 0.15
    assert abs(halo.sky - SKY0) < 3.0
    r_true = (HALO_A / (0.1 * SKY0)) ** (1.0 / HALO_ALPHA)  # ~43.5 px
    assert 0.8 * r_true < halo.sky_radius < 1.25 * r_true


def test_background_under_the_halo_is_unbiased_with_new_defaults(
    scene: dict, runs: dict
) -> None:
    bias = halo_bias(scene, runs["default"][0])
    assert abs(bias.mean()) < 3.0
    assert np.abs(bias).max() < 3.0


def test_old_fixed_radius_over_subtracts_under_the_halo(
    scene: dict, runs: dict
) -> None:
    """Documents the fault: the fixed 15 px radius takes halo light as sky."""
    old = halo_bias(scene, runs["old"][0])
    new = halo_bias(scene, runs["default"][0])
    assert old.mean() > 15.0  # five times the tolerance asked of the new default
    assert old.mean() > 10.0 * abs(new.mean())


def test_sky_pixels_lie_outside_the_halo_radius(scene: dict, runs: dict) -> None:
    diag = runs["default"][1]
    r_sky = diag.halo.sky_radius
    assert np.all(scene["r"][diag.bkg_mask] >= r_sky - 1.0)
    # The fixed radius alone would have used much closer pixels.
    assert scene["r"][runs["old"][1].bkg_mask].min() < 30.0


def test_halo_aware_off_reproduces_the_fixed_exclusion_radius(
    scene: dict, runs: dict
) -> None:
    diag = runs["old"][1]
    assert diag.halo is not None and not diag.halo.ok
    assert np.all(diag.exclusion_mask[scene["r"] <= 14.5])
    # Only the circle and the bleed-column band are excluded: nothing at 20 px
    # (rows beyond the bleed) away from the star.
    far = (scene["r"] > 20.0) & (np.abs(np.arange(NX) - COL0)[None, :] > 2)
    assert not np.any(diag.exclusion_mask[far])
    assert diag.temporal is None


def test_small_stamp_without_a_halo_is_unchanged_by_the_new_defaults() -> None:
    """No saturated star and < 50 cadences: new defaults == legacy behaviour."""
    tpf = make_synthetic_tpf().tpf
    a, da = subtract_background(tpf, return_diagnostics=True)
    b, db = subtract_background(
        tpf, halo_aware=False, temporal_prior=False, return_diagnostics=True
    )
    np.testing.assert_array_equal(da.coeffs, db.coeffs)
    np.testing.assert_array_equal(da.bkg_chol, db.bkg_chol)
    np.testing.assert_array_equal(a.hdu[1].data["FLUX_BKG"], b.hdu[1].data["FLUX_BKG"])
    np.testing.assert_array_equal(a.hdu[1].data["FLUX_ERR"], b.hdu[1].data["FLUX_ERR"])


def test_fit_halo_profile_unit() -> None:
    ny, nx = 60, 30
    rr, cc = np.indices((ny, nx), dtype=float)
    r = np.hypot(rr - 30.0, cc - 15.0)
    img = 2.0e4 * np.maximum(r, 1.0) ** -2.0 + 90.0
    img += np.random.default_rng(3).normal(0.0, 0.5, img.shape)
    ok = fit_halo_profile(img, np.ones((ny, nx), bool), (30.0, 15.0), 5.0)
    assert ok.ok
    assert abs(ok.alpha - 2.0) < 0.1 and abs(ok.sky - 90.0) < 2.0
    assert abs(ok.amplitude - 2.0e4) / 2.0e4 < 0.15
    # A stamp that spans too small a range of radii cannot separate halo from sky.
    narrow = fit_halo_profile(img, r < 9.0, (30.0, 15.0), 5.0)
    assert not narrow.ok and narrow.message


# ---------------------------------------------------------------- order cap, no sky


def test_order_cap_rule() -> None:
    sky = np.zeros((40, 20), dtype=bool)
    sky[:8, :] = True
    sky[-8:, :] = True
    # Sky on both sides along both axes: the order is only limited by the thinner side.
    assert cap_order_to_target_support((1, 1), sky, (20.0, 10.0)) == ((1, 1), None)
    assert cap_order_to_target_support((20, 1), sky, (20.0, 10.0))[0] == (8, 1)
    # Sky only on one side of the star along the rows: no extrapolation, constant.
    one_sided = sky.copy()
    one_sided[-8:, :] = False
    capped, note = cap_order_to_target_support((1, 1), one_sided, (20.0, 10.0))
    assert capped == (0, 0) and note
    # Same along columns.
    left = np.zeros((40, 20), dtype=bool)
    left[:, :5] = True
    assert cap_order_to_target_support((1, 1), left, (20.0, 10.0))[0] == (0, 0)


def test_one_sided_sky_fits_a_constant_not_an_extrapolated_plane() -> None:
    # Only the top strip is left.  A flat sky, so that the constant is exact.
    sc = make_scene(bad_rows=((3, 69), (151, 220)), gradient=0.0)
    with pytest.warns(UserWarning, match="order capped"):
        est, diag = estimate_background(
            sc["cube"], pixel_quality=sc["pq"], time=sc["t"],
            quality=sc["quality"], return_diagnostics=True,
        )
    assert diag.effective_order == (0, 0)
    assert diag.order_cap_note
    assert abs(halo_bias(sc, est).mean()) < 3.0


def test_no_sky_pixels_is_an_error_and_sky_level_is_the_escape(scene: dict) -> None:
    sc = make_scene(bad_rows=((0, 69), (151, 220)))  # nothing beyond ~40 px
    with pytest.raises(NoSkyPixelsError, match="sky_level"):
        fit(sc)
    est, diag = fit(sc, sky_level=SKY0, sky_level_err=2.0)
    bkg = np.asarray(est.bkg)
    np.testing.assert_allclose(bkg, SKY0)
    np.testing.assert_allclose(np.asarray(est.bkg_err), 2.0)
    assert diag.sky_level == SKY0 and diag.effective_order == (0, 0)


def test_sky_level_in_a_tpf_writes_the_level_and_header_card() -> None:
    tpf = make_synthetic_tpf().tpf
    out = subtract_background(tpf, sky_level=100.0, sky_level_err=1.0)
    data = out.hdu[1].data
    np.testing.assert_allclose(data["FLUX_BKG"], 100.0)
    np.testing.assert_allclose(data["FLUX_BKG_ERR"], 1.0)
    assert out.hdu[1].header["TBSKYLEV"] == 100.0


def test_bad_eps_sky_is_rejected(scene: dict) -> None:
    with pytest.raises(ValueError, match="eps_sky"):
        fit(scene, eps_sky=0.0)


# ---------------------------------------------------------------- temporal prior


def test_temporal_prior_removes_high_frequency_noise_and_follows_the_ramp(
    scene: dict, runs: dict
) -> None:
    raw = halo_bias(scene, runs["per_cadence"][0])
    smooth = halo_bias(scene, runs["default"][0])
    before_ramp = np.arange(N_CAD) < GAP[0]
    assert hf_scatter(raw[before_ramp]) >= 3.0 * hf_scatter(smooth[before_ramp])
    ramp = scene["ramp"] > 2.0  # the fast ramp, still > 2 e/s
    assert ramp.sum() >= 10
    assert np.abs(smooth[ramp]).max() < 3.0  # followed, not smoothed away


def test_temporal_prior_hyperparameters_and_flags(runs: dict) -> None:
    temporal = runs["default"][1].temporal
    assert temporal.applied
    assert np.all(temporal.timescale > 0.0) and np.all(temporal.amplitude > 0.0)
    assert N_CAD - 5 <= temporal.n_fit <= N_CAD
    assert not temporal.flagged.any()


def test_temporal_prior_off_matches_the_per_cadence_fit(runs: dict) -> None:
    est_off, d_off = runs["per_cadence"]
    est_on, d_on = runs["default"]
    assert d_off.temporal is None
    # The raw per-cadence coefficients are kept and are exactly the prior-off output.
    np.testing.assert_array_equal(d_on.coeffs_raw, d_off.coeffs)
    assert not np.array_equal(d_on.coeffs, d_off.coeffs)
    # Same pixels and basis: only the per-cadence numbers change.
    np.testing.assert_array_equal(d_on.bkg_mask, d_off.bkg_mask)
    np.testing.assert_array_equal(d_on.bkg_basis, d_off.bkg_basis)
    # The smoothed covariance is smaller than the per-cadence one in the sky level.
    assert d_on.bkg_chol[:, 0, 0].mean() < d_off.bkg_chol[:, 0, 0].mean()


def test_stray_light_cadences_keep_their_per_cadence_estimate() -> None:
    sc = make_scene(seed=2)
    bad = slice(200, 216)
    sc["cube"][bad] += 30.0  # an unmodelled brightening on flagged cadences
    sc["sky"][bad] += 30.0
    sc["quality"][bad] |= STRAYLIGHT
    est, diag = fit(sc)
    flagged = np.zeros(N_CAD, dtype=bool)
    flagged[bad] = True
    assert diag.temporal.applied
    np.testing.assert_array_equal(diag.temporal.flagged, flagged)
    np.testing.assert_array_equal(diag.coeffs[flagged], diag.coeffs_raw[flagged])
    bias = halo_bias(sc, est)
    assert np.abs(bias[flagged]).max() < 3.0  # per-cadence estimate follows the truth
    near = np.r_[184:200, 216:232]
    assert np.abs(bias[near]).max() < 3.0  # neighbours are not dragged by it


def test_gaps_and_missing_cadences_are_interpolated() -> None:
    sc = make_scene(seed=3)
    sc["cube"][100:105] = np.nan  # five cadences with no data at all
    est, diag = fit(sc)
    assert diag.temporal.applied
    bkg = np.asarray(est.bkg)
    assert np.all(np.isfinite(bkg))
    bias = halo_bias(sc, est)
    assert np.abs(bias[100:105]).max() < 3.0
    assert np.abs(bias).max() < 3.0  # including across the 0.5 d time gap


def test_an_outlier_cadence_is_gated() -> None:
    sc = make_scene(seed=4)
    sc["cube"][60] += 40.0  # one cadence with a 40 e/s excess, not flagged
    sc["sky"][60] += 40.0
    est, diag = fit(sc)
    assert diag.temporal.gated[60] and diag.temporal.gated.sum() <= 3
    # The smoother does not follow the spike (the gated cadence is interpolated).
    assert abs(halo_bias(sc, est)[60] + 40.0) < 5.0


# ---------------------------------------------------------------- smoother unit tests


def _toy_coefficients(n: int = 400, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0, n)
    truth = 100.0 + 5.0 * np.sin(2.0 * np.pi * t / 7.0)
    sigma = 0.5
    coeffs = (truth + rng.normal(0.0, sigma, n))[:, None]
    chol = np.full((n, 1, 1), sigma)
    return t, truth, coeffs, chol


def test_smoother_beats_the_measurement_noise() -> None:
    t, truth, coeffs, chol = _toy_coefficients()
    res = smooth_coefficients(coeffs, chol, t)
    assert res.applied
    assert np.std(res.coeffs[:, 0] - truth) < 0.4 * np.std(coeffs[:, 0] - truth)
    # Reported uncertainty is smaller than the measurement and about right.
    assert res.chol[:, 0, 0].mean() < 0.5 * chol[0, 0, 0]
    pull = (res.coeffs[:, 0] - truth) / res.chol[:, 0, 0]
    assert 0.5 < np.std(pull) < 2.0


def test_smoother_skips_short_series_and_missing_times() -> None:
    t, _, coeffs, chol = _toy_coefficients(n=30)
    short = smooth_coefficients(coeffs, chol, t)
    assert not short.applied and short.reason
    np.testing.assert_array_equal(short.coeffs, coeffs)
    t, _, coeffs, chol = _toy_coefficients()
    no_time = smooth_coefficients(coeffs, chol, None)
    assert not no_time.applied and "time" in no_time.reason


# ---------------------------------------------------------------- header cards


def test_header_records_prior_and_skip_reason() -> None:
    tpf = make_synthetic_tpf(n_raw=120).tpf
    out, diag = subtract_background(tpf, return_diagnostics=True)
    hdr = out.hdu[1].header
    assert diag.temporal.applied and hdr["TBTPRIOR"] is True
    assert hdr["TBAMP01"] > 0 and hdr["TBELL01"] > 0
    short = subtract_background(make_synthetic_tpf().tpf)  # 40 cadences
    assert short.hdu[1].header["TBTPRIOR"] is False
    assert "TBTPNOTE" in short.hdu[1].header
    off = subtract_background(tpf, temporal_prior=False)
    assert "TBTPRIOR" not in off.hdu[1].header


def test_header_records_the_halo_selection_for_a_saturated_star() -> None:
    tpf = make_synthetic_tpf(n_raw=60, ny=60, nx=30, star_peak=5.0e5).tpf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = subtract_background(tpf)
    hdr = out.hdu[1].header
    assert "TBHALO" in hdr and "TBHALOFB" in hdr
    assert hdr["TBHALO"] == (not hdr["TBHALOFB"])
    if hdr["TBHALO"]:
        assert hdr["TBSKYRAD"] > 0 and hdr["TBSKYN"] > 0
        assert hdr["TBSKYR1"] > hdr["TBSKYR0"]


def test_unit_aware_arrays_still_work(scene: dict) -> None:
    est = estimate_background(
        scene["cube"][:60] * u.electron / u.s, pixel_quality=scene["pq"],
        time=scene["t"][:60],
    )
    assert est.bkg.unit == u.electron / u.s
