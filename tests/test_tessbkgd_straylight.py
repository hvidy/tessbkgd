"""Stray-light episodes, and strap columns as a last resort for the sky.

Stray light: the quiet sky changes by a fraction of an e/s per cadence, but during
scattered-light episodes it jumps by tens to hundreds of e/s per cadence, with
gradients across the stamp.  In real 2-min data these episodes carry no QUALITY
bit, and a Matern prior fitted to them is far too loose for the quiet cadences.
The scene is the halo scene of ``test_tessbkgd_halo_prior`` with such an episode
(about 4 per cent of the cadences) added.

Strap columns: ``STRAP_COL`` pixels normally stay out of the sky, but a stamp whose
other columns are full of a bright star's bleed trail would be left with almost no
sky at all.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from astropy.io import fits

import tessbkgd.temporal as temporal_module
from conftest import make_synthetic_tpf
from tessbkgd import (
    BackgroundConfig,
    PixelQuality,
    estimate_background,
    subtract_background,
)
from tessbkgd.temporal import (
    DETECTED_STRAYLIGHT_BIT,
    HALO_STRAYLIGHT_BIT,
    find_straylight_episodes,
    smooth_coefficients,
)
from test_tessbkgd_halo_prior import (
    N_CAD,
    NX,
    NY,
    ROW0,
    fit,
    halo_bias,
    hf_scatter,
    make_scene,
)

EPISODE = slice(220, 232)  # 12 of 300 cadences = 4 per cent
# Sky excess (e/s) in the episode: up and down by 35-170 e/s per cadence.
EXCESS = np.array([60, 25, 110, 70, 180, 90, 260, 140, 80, 190, 40, 15], dtype=float)


def make_episode_scene(seed: int = 5) -> dict:
    """The halo scene plus a gradient-bearing scattered-light episode, unflagged."""
    sc = make_scene(seed=seed)
    rr = np.arange(NY, dtype=float)[:, None] * np.ones((1, NX))
    shape = 1.0 + 0.8 * (rr - ROW0) / NY  # the excess is not spatially constant
    sc["cube"][EPISODE] += EXCESS[:, None, None] * shape[None]
    sc["sky"][EPISODE] += EXCESS[:, None, None] * shape[None]
    return sc


@pytest.fixture(scope="module")
def clean() -> tuple:
    return fit(make_scene(seed=5))


@pytest.fixture(scope="module")
def episode() -> tuple:
    sc = make_episode_scene()
    return sc, *fit(sc)


# ---------------------------------------------------------------- stray light


def test_the_episode_is_found_from_the_data_alone(episode: tuple) -> None:
    sc, _, diag = episode
    assert not sc["quality"].any()  # nothing in QUALITY says "stray light"
    det = diag.temporal.detected
    assert det[EPISODE].all()
    # Padding and the tail of the episode add a few cadences, no more.
    assert det.sum() <= (EPISODE.stop - EPISODE.start) + 8
    assert not det[: EPISODE.start - 5].any() and not det[EPISODE.stop + 5 :].any()
    np.testing.assert_array_equal(diag.temporal.flagged, det)


def test_a_quiet_scene_has_no_episodes(clean: tuple) -> None:
    _, diag = clean
    assert diag.temporal.detected is not None and not diag.temporal.detected.any()


def test_episode_does_not_loosen_the_prior_for_the_quiet_cadences(
    clean: tuple, episode: tuple
) -> None:
    _, _, diag = episode
    quiet = diag.temporal
    ref = clean[1].temporal
    # The sky level (coefficient 0) is the one the data constrain well.
    np.testing.assert_allclose(quiet.amplitude[0], ref.amplitude[0], rtol=0.3)
    np.testing.assert_allclose(quiet.timescale[0], ref.timescale[0], rtol=0.3)
    assert quiet.n_fit >= N_CAD - 12 - 8 - 5


def test_quiet_cadences_stay_smooth_and_episode_cadences_stay_honest(
    episode: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    sc, est, diag = episode
    flagged = diag.temporal.flagged
    # Flagged cadences keep their own per-cadence estimate, which follows the truth.
    np.testing.assert_array_equal(diag.coeffs[flagged], diag.coeffs_raw[flagged])
    bias = halo_bias(sc, est)
    assert np.abs(bias[flagged]).max() < 5.0
    # Without detection the episode drives the hyperparameters: the quiet cadences
    # before it come out much noisier.
    monkeypatch.setattr(
        temporal_module, "find_straylight_episodes",
        lambda c, t, usable, *, return_capped=False, return_raw=False, **_: (
            (np.zeros(c.shape[0], bool), False, np.zeros(c.shape[0], bool))
            if return_raw
            else (np.zeros(c.shape[0], bool), False)
            if return_capped
            else np.zeros(c.shape[0], bool)
        ),
    )
    est_blind, _ = fit(sc)
    quiet = np.arange(N_CAD) < 140
    mine = hf_scatter(bias[quiet])
    blind = hf_scatter(halo_bias(sc, est_blind)[quiet])
    assert blind >= 3.0 * mine


def test_a_single_spike_and_a_one_way_ramp_are_not_episodes() -> None:
    n = 400
    t = 1.0 + 0.0014 * np.arange(n)
    rng = np.random.default_rng(0)
    y = 140.0 + rng.normal(0.0, 0.4, size=(n, 1))
    ok = np.ones(n, bool)
    spiked = y.copy()
    spiked[100] += 200.0
    assert not find_straylight_episodes(spiked, t, ok).any()
    k = np.arange(n)
    ramped = y + np.where(k > 200, 30.0 * (1 - np.exp(-(k - 200) / 6.0)), 0.0)[:, None]
    assert not find_straylight_episodes(ramped, t, ok).any()
    jumpy = y.copy()
    jumpy[250:262, 0] += np.array([80, 5, 90, 10, 70, 0, 85, 20, 60, 0, 75, 10.0])
    found = find_straylight_episodes(jumpy, t, ok)
    # The episode plus half an hour (about 16 cadences here) either side.
    assert found[250:262].all() and found.sum() <= 12 + 2 * 16
    assert not found[:230].any() and not found[280:].any()


def test_tail_of_an_episode_is_flagged_until_the_level_is_quiet() -> None:
    n = 600
    t = 1.0 + 0.0014 * np.arange(n)
    rng = np.random.default_rng(1)
    y = 140.0 + rng.normal(0.0, 0.4, size=(n, 1))
    y[300:310, 0] += np.array([100, 10, 120, 5, 90, 0, 110, 10, 100, 60.0])
    y[310:360, 0] += 60.0 * np.exp(-np.arange(50) / 20.0)  # slow decay, small steps
    found = find_straylight_episodes(y, t, np.ones(n, bool))
    assert found[300:360].all()  # the decay is followed while it is still > 8 sigma
    # Half an hour of padding (15 cadences here) either side, and nothing else.
    assert not found[:280].any() and not found[376:].any()


def test_quality_bit_4096_is_set_in_the_product() -> None:
    truth = make_synthetic_tpf(n_raw=200, mode="mundey_v2", seed=3)
    tpf = truth.tpf
    flux = tpf.hdu[1].data["FLUX"]
    ep = slice(120, 132)
    flux[ep] += EXCESS[:, None, None]  # spatially constant jumps, up and down
    q_before = np.array(tpf.hdu[1].data["QUALITY"])
    out = subtract_background(tpf)
    q = np.asarray(out.hdu[1].data["QUALITY"])
    h = out.hdu[1].header
    assert h["TBTPRIOR"] and h["TBTPDET"] > 0
    bit = DETECTED_STRAYLIGHT_BIT
    newly = (q & bit != 0) & (q_before & bit == 0)
    assert newly[ep].all() and newly.sum() == h["TBTPDET"] <= 12 + 6
    # Nothing else in QUALITY changed.
    np.testing.assert_array_equal(q & ~np.int32(DETECTED_STRAYLIGHT_BIT), q_before)
    assert h["TBTPBAIL"] is False


def _make_2min_earthshine_tpf(
    *,
    n_raw: int = 1000,
    dt: float = 1.0 / 720.0,
    seed: int = 11,
    episodes: tuple[tuple[int, int, float], ...] = (),
):
    """Build a synthetic TPF with quiet sky 140 +- 0.5 e-/s/px + episodes."""
    truth = make_synthetic_tpf(
        n_raw=n_raw,
        ny=12,
        nx=14,
        mode="mundey_v2",
        sky_base=140.0,
        sky_grad_x=0.0,
        sky_grad_y=0.0,
        quality_bad_indices=(),
        seed=seed,
    )
    tpf = truth.tpf
    rng = np.random.default_rng(seed)
    t = 3660.0 + dt * np.arange(n_raw, dtype=np.float64)
    tpf.hdu[1].data["TIME"][:] = t

    star = truth.star_raw[0]
    ny, nx = star.shape
    n_sky = int(truth.sky_pixel_mask.sum())
    span = max(float(t[-1] - t[0]), dt)
    period = min(0.8 * span, 5.0)
    quiet_sky = 140.0 + 1.5 * np.sin(2.0 * np.pi * (t - t[0]) / period)
    pix_sigma = 0.5 * np.sqrt(n_sky)
    sky_true = quiet_sky.copy()
    for start, stop, peak in episodes:
        m = stop - start
        profile = np.sin(np.linspace(0.0, np.pi, m)) ** 1.2
        sky_true[start:stop] += (peak - 140.0) * profile
    flux = (
        star[None, :, :]
        + sky_true[:, None, None]
        + rng.normal(0.0, pix_sigma, size=(n_raw, ny, nx))
    )

    tpf.hdu[1].data["FLUX"][:] = flux.astype(np.float32)
    tpf.hdu[1].data["FLUX_ERR"][:] = np.full(
        (n_raw, ny, nx), pix_sigma, dtype=np.float32
    )
    return tpf, sky_true


def test_heavy_earthshine_is_flagged_not_bailed_out() -> None:
    """Three perigee Earthshine episodes over more than a third of a sector must not
    silently bail out."""
    # 130 + 130 + 100 = 360 / 1000 cadences (36%), peaking at 800, 600, 250 e-/s/px.
    heavy_episodes = (
        (90, 220, 800.0),
        (420, 550, 600.0),
        (770, 870, 250.0),
    )
    tpf_quiet, _ = _make_2min_earthshine_tpf(n_raw=1000, seed=11, episodes=())
    tpf_heavy, _ = _make_2min_earthshine_tpf(
        n_raw=1000, seed=11, episodes=heavy_episodes
    )

    out_ref, diag_ref = subtract_background(
        tpf_quiet, order=0, halo_aware=False, return_diagnostics=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_heavy, diag_heavy = subtract_background(
            tpf_heavy, order=0, halo_aware=False, return_diagnostics=True
        )

    assert out_ref.hdu[1].header["TBTPBAIL"] is False
    hdr = out_heavy.hdu[1].header
    assert hdr["TBTPRIOR"] is True
    assert hdr["TBTPDET"] >= 350
    assert hdr["TBTPBAIL"] is False
    assert diag_heavy.temporal is not None and not diag_heavy.temporal.capped
    assert diag_ref.temporal is not None
    np.testing.assert_allclose(
        diag_heavy.temporal.amplitude[0], diag_ref.temporal.amplitude[0], rtol=0.35
    )

    # Also verify multi-orbit (20 d) smooth domes exercising the sliding 3 d baseline.
    tpf_mo_ref, _ = _make_2min_earthshine_tpf(
        n_raw=1000, dt=0.02, seed=13, episodes=()
    )
    # Four 1.8 d episodes = 360/1000 (36%), smooth slopes below rate threshold.
    mo_episodes = (
        (60, 150, 800.0),
        (310, 400, 600.0),
        (560, 650, 250.0),
        (810, 900, 400.0),
    )
    tpf_mo, sky_mo = _make_2min_earthshine_tpf(
        n_raw=1000, dt=0.02, seed=13, episodes=mo_episodes
    )
    _, diag_mo_ref = subtract_background(
        tpf_mo_ref, order=0, halo_aware=False, return_diagnostics=True
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out_mo, diag_mo = subtract_background(
            tpf_mo, order=0, halo_aware=False, return_diagnostics=True
        )
    assert out_mo.hdu[1].header["TBTPDET"] >= 340
    assert out_mo.hdu[1].header["TBTPBAIL"] is False
    assert diag_mo.temporal is not None and diag_mo_ref.temporal is not None
    assert diag_mo.temporal.amplitude[0] < 2.0 * diag_mo_ref.temporal.amplitude[0]
    bkg_mo = np.median(out_mo.hdu[1].data["FLUX_BKG"], axis=(1, 2))
    assert float(np.max(np.abs(bkg_mo - sky_mo))) < 5.0


def test_over_50pct_glare_warns_and_caps_instead_of_silent_zero() -> None:
    """When >50% of usable cadences trigger, warn and cap to top 50% excess."""
    over50_episodes = (
        (40, 130, 600.0),
        (200, 295, 700.0),
        (370, 460, 500.0),
        (540, 630, 800.0),
        (720, 815, 450.0),
    )
    tpf, sky_true = _make_2min_earthshine_tpf(
        n_raw=1000, seed=17, episodes=over50_episodes
    )
    n_usable = int(np.count_nonzero(tpf.quality_mask))

    with pytest.warns(UserWarning, match="capping to top"):
        out, diag = subtract_background(
            tpf, order=0, halo_aware=False, return_diagnostics=True
        )

    assert diag.temporal is not None
    assert diag.temporal.applied is True
    assert diag.temporal.capped is True
    hdr = out.hdu[1].header
    assert hdr["TBTPBAIL"] is True
    assert 0 < hdr["TBTPDET"] <= int(0.50 * n_usable)
    assert hdr["TBTPDET"] == int(diag.temporal.detected.sum())
    # The raw detection, the cap and the overflow are recorded, and the overflow is
    # not hidden: raw = written + overflow, and the cap is the default 50 per cent.
    assert hdr["TBTPMAX"] == 0.5
    assert hdr["TBTPRAW"] > hdr["TBTPDET"]
    assert hdr["TBTPOVER"] == hdr["TBTPRAW"] - hdr["TBTPDET"]
    assert hdr["TBTPRAW"] == int(diag.temporal.raw_detected.sum())
    # Background stays accurate on both quiet cadences and peak-glare cadences.
    bkg_med = np.median(out.hdu[1].data["FLUX_BKG"], axis=(1, 2))
    quiet_mask = sky_true < 150.0
    peak_mask = sky_true > 300.0
    assert float(np.median(np.abs(bkg_med[quiet_mask] - sky_true[quiet_mask]))) < 1.5
    assert float(np.max(np.abs(bkg_med[peak_mask] - sky_true[peak_mask]))) < 5.0


def _glare_coefficients(
    episodes: tuple[tuple[int, int, float], ...], n: int = 1000, seed: int = 23
):
    """Sky-level coefficient series: quiet 140 +- 0.5 e/s plus smooth glare domes."""
    dt = 1.0 / 720.0
    t = 3660.0 + dt * np.arange(n)
    rng = np.random.default_rng(seed)
    sky = 140.0 + 1.5 * np.sin(2.0 * np.pi * (t - t[0]) / min(0.8 * (n * dt), 5.0))
    for start, stop, peak in episodes:
        m = stop - start
        sky[start:stop] += (peak - 140.0) * np.sin(np.linspace(0.0, np.pi, m)) ** 1.2
    y = (sky + rng.normal(0.0, 0.5, size=n))[:, None]
    chol = np.full((n, 1, 1), 0.5)
    return y, chol, t, sky


OVER_CAP_EPISODES = (
    (40, 130, 600.0),
    (200, 295, 700.0),
    (370, 460, 500.0),
    (540, 630, 800.0),
    (720, 815, 450.0),
)


def test_glare_over_the_cap_is_kept_out_of_the_quiet_sky_fit() -> None:
    """Detected glare that the cap leaves unflagged must not be smoothed as quiet sky.

    The cap limits how many flags are written, not what is glare: the overflow is
    excluded from the smoother's measurements (so the Matern amplitude and the
    quiet-cadence smoothing do not depend on the cap) and keeps its own estimate.
    """
    y, chol, t, sky = _glare_coefficients(OVER_CAP_EPISODES)

    # Cap of 30 per cent: about half the cadences are glare, so the cap bites.
    with pytest.warns(UserWarning, match="capping to top"):
        capped = smooth_coefficients(y, chol, t, max_flagged_fraction=0.30)
    # Cap of 80 per cent: nothing is over it, every detected cadence is written.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        free = smooth_coefficients(y, chol, t, max_flagged_fraction=0.80)

    assert capped.applied and free.applied
    assert capped.capped and not free.capped
    assert capped.max_flagged_fraction == 0.30 and free.max_flagged_fraction == 0.80
    n = y.shape[0]
    assert int(capped.detected.sum()) <= int(0.30 * n)
    assert int(capped.raw_detected.sum()) > int(capped.detected.sum())
    overflow = capped.raw_detected & ~capped.detected
    assert overflow.any()

    # Detection does not depend on the cap; only how much of it is written does.
    np.testing.assert_array_equal(capped.raw_detected, free.raw_detected)
    np.testing.assert_array_equal(free.detected, free.raw_detected)

    # The overflow is not a measurement, and the fit is the same as without a cap.
    assert not (capped.used & capped.raw_detected).any()
    np.testing.assert_array_equal(capped.used, free.used)
    np.testing.assert_allclose(capped.amplitude, free.amplitude, rtol=1e-6)
    np.testing.assert_allclose(capped.timescale, free.timescale, rtol=1e-6)

    # Overflow cadences keep their own estimate (the GP, which only knows the quiet
    # sky, would put a few e/s on cadences that sit hundreds above it).
    assert capped.flagged[overflow].all()
    np.testing.assert_array_equal(capped.coeffs[overflow], y[overflow])
    np.testing.assert_array_equal(capped.chol[overflow], chol[overflow])
    np.testing.assert_allclose(capped.coeffs, free.coeffs, rtol=1e-6)


def test_max_flagged_fraction_reaches_the_public_entry_points() -> None:
    """``max_flagged_fraction`` works from the config, the keyword and the header."""
    tpf, sky_true = _make_2min_earthshine_tpf(
        n_raw=1000, seed=17, episodes=OVER_CAP_EPISODES
    )
    n_usable = int(np.count_nonzero(tpf.quality_mask))

    with pytest.warns(UserWarning, match="capping to top"):
        out_default, diag_default = subtract_background(
            tpf, order=0, halo_aware=False, return_diagnostics=True
        )
    with pytest.warns(UserWarning, match="capping to top"):
        out_cfg, diag_cfg = subtract_background(
            tpf, order=0, halo_aware=False,
            config=BackgroundConfig(max_flagged_fraction=0.30),
            return_diagnostics=True,
        )
    with pytest.warns(UserWarning, match="capping to top"):
        out_kw, diag_kw = subtract_background(
            tpf, order=0, halo_aware=False, max_flagged_fraction=0.30,
            return_diagnostics=True,
        )

    for out, diag, cap in (
        (out_default, diag_default, 0.5),
        (out_cfg, diag_cfg, 0.30),
        (out_kw, diag_kw, 0.30),
    ):
        hdr = out.hdu[1].header
        assert hdr["TBTPMAX"] == cap and diag.temporal.max_flagged_fraction == cap
        assert hdr["TBTPBAIL"] is True
        assert hdr["TBTPDET"] <= int(cap * n_usable)
        assert hdr["TBTPOVER"] == hdr["TBTPRAW"] - hdr["TBTPDET"]
        # No detected glare cadence is a measurement, written or not.
        assert not (diag.temporal.used & diag.temporal.raw_detected).any()
    # The detection is the same whatever the cap; a tighter cap writes fewer flags
    # and leaves more of it as overflow.
    assert out_cfg.hdu[1].header["TBTPRAW"] == out_default.hdu[1].header["TBTPRAW"]
    assert out_kw.hdu[1].header["TBTPDET"] == out_cfg.hdu[1].header["TBTPDET"]
    assert out_cfg.hdu[1].header["TBTPDET"] < out_default.hdu[1].header["TBTPDET"]
    assert out_cfg.hdu[1].header["TBTPOVER"] > out_default.hdu[1].header["TBTPOVER"]
    # The overflow is still glare, and the background follows it.
    bkg = np.median(out_cfg.hdu[1].data["FLUX_BKG"], axis=(1, 2))
    peak = sky_true > 300.0
    assert float(np.max(np.abs(bkg[peak] - sky_true[peak]))) < 5.0

    # estimate_background takes the keyword too, and validates it.
    est_diag = estimate_background(
        tpf, order=0, halo_aware=False, max_flagged_fraction=0.30,
        return_diagnostics=True,
    )[1]
    assert est_diag.temporal.max_flagged_fraction == 0.30
    with pytest.raises(ValueError, match="max_flagged_fraction"):
        BackgroundConfig(max_flagged_fraction=0.0)
    with pytest.raises(ValueError, match="max_flagged_fraction"):
        estimate_background(tpf, max_flagged_fraction=1.5)


def test_halo_quality_target_warns_that_halophot_does_not_read_it() -> None:
    """halophot does not read the separate HALO_QUALITY column: say so."""
    tpf = make_synthetic_tpf(n_raw=60, mode="mundey_v2", seed=9).tpf
    with pytest.warns(UserWarning, match="halophot does not read that column"):
        subtract_background(tpf, temporal_prior=False, flag_target="halo_quality")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        subtract_background(tpf, temporal_prior=False, flag_target="quality")
        subtract_background(tpf, temporal_prior=False, flag_target="none")


def test_straylight_constants_are_exported_and_the_cli_takes_the_options() -> None:
    import tessbkgd
    from tessbkgd.cli import build_parser

    assert tessbkgd.HALO_STRAYLIGHT_BIT == HALO_STRAYLIGHT_BIT == 1 << 16
    assert tessbkgd.DETECTED_STRAYLIGHT_BIT == DETECTED_STRAYLIGHT_BIT == 4096
    assert {"HALO_STRAYLIGHT_BIT", "DETECTED_STRAYLIGHT_BIT"} <= set(tessbkgd.__all__)

    args = build_parser().parse_args(
        ["in.fits", "--flag-target", "halo_quality", "--max-flagged-fraction", "0.4"]
    )
    assert args.flag_target == "halo_quality" and args.max_flagged_fraction == 0.4
    defaults = build_parser().parse_args(["in.fits"])
    assert defaults.flag_target is None and defaults.max_flagged_fraction is None
    with pytest.raises(SystemExit):
        build_parser().parse_args(["in.fits", "--flag-target", "bogus"])


@pytest.mark.filterwarnings("ignore:flag_target=.halo_quality.:UserWarning")
def test_halo_quality_sidecar_preserves_spoc_quality_untouched() -> None:
    """flag_target='halo_quality' writes bit 65536 to HALO_QUALITY, leaving QUALITY."""
    truth = make_synthetic_tpf(n_raw=200, mode="mundey_v2", seed=3)
    tpf = truth.tpf
    flux = tpf.hdu[1].data["FLUX"]
    ep = slice(120, 132)
    flux[ep] += EXCESS[:, None, None]
    q_before = np.array(tpf.hdu[1].data["QUALITY"])

    out, diag = subtract_background(
        tpf,
        config=BackgroundConfig(flag_target="halo_quality"),
        return_diagnostics=True,
    )
    assert diag.temporal is not None and diag.temporal.detected is not None
    np.testing.assert_array_equal(out.hdu[1].data["QUALITY"], q_before)
    hq = np.asarray(out.hdu[1].data["HALO_QUALITY"])
    assert hq.dtype.kind in ("i", "u") and hq.dtype.itemsize == 4
    assert np.all((hq[ep] & HALO_STRAYLIGHT_BIT) != 0)
    np.testing.assert_array_equal(
        (hq & HALO_STRAYLIGHT_BIT) != 0, diag.temporal.detected
    )
    assert out.hdu[1].header["TBTPDET"] == int(diag.temporal.detected.sum())
    assert out.hdu[1].header["TBTPBAIL"] is False

    # Pre-existing HALO_QUALITY bits are preserved, while stale HALO_STRAYLIGHT_BIT
    # flags are cleared on idempotent re-runs.
    extra_bit = np.int32(1 << 17)
    existing = np.zeros(len(tpf.hdu[1].data), dtype=np.int32)
    existing[5] = extra_bit | np.int32(HALO_STRAYLIGHT_BIT)  # stale straylight bit
    existing[125] = extra_bit
    new_col = fits.Column(name="HALO_QUALITY", format="J", array=existing)
    tpf.hdu[1] = fits.BinTableHDU.from_columns(
        fits.ColDefs([*tpf.hdu[1].columns, new_col]),
        header=tpf.hdu[1].header.copy(),
        name=tpf.hdu[1].name,
    )
    out2 = subtract_background(tpf, flag_target="halo_quality")
    np.testing.assert_array_equal(out2.hdu[1].data["QUALITY"], q_before)
    hq2 = np.asarray(out2.hdu[1].data["HALO_QUALITY"])
    assert (hq2[5] & extra_bit) != 0 and (hq2[5] & HALO_STRAYLIGHT_BIT) == 0
    assert (hq2[125] & extra_bit) != 0 and (hq2[125] & HALO_STRAYLIGHT_BIT) != 0

    # Re-running with temporal_prior=False clears stale HALO_STRAYLIGHT_BIT and
    # removes stale TBTP* / TBAMP* header cards.
    out3 = subtract_background(out2, temporal_prior=False, flag_target="halo_quality")
    hq3 = np.asarray(out3.hdu[1].data["HALO_QUALITY"])
    assert (hq3 & HALO_STRAYLIGHT_BIT).sum() == 0
    assert (hq3[5] & extra_bit) != 0 and (hq3[125] & extra_bit) != 0
    for stale_key in (
        "TBTPRIOR", "TBTPDET", "TBTPBAIL", "TBTPRAW", "TBTPMAX", "TBTPOVER",
        "TBAMP01", "TBELL01",
    ):
        assert stale_key not in out3.hdu[1].header

    # Narrow int16 HALO_QUALITY column is always promoted to 32-bit FITS 'J'.
    tpf_narrow = make_synthetic_tpf(n_raw=60, mode="mundey_v2", seed=9).tpf
    narrow_col = fits.Column(
        name="HALO_QUALITY", format="I", array=np.zeros(60, dtype=np.int16)
    )
    tpf_narrow.hdu[1] = fits.BinTableHDU.from_columns(
        fits.ColDefs([*tpf_narrow.hdu[1].columns, narrow_col]),
        header=tpf_narrow.hdu[1].header.copy(),
        name=tpf_narrow.hdu[1].name,
    )
    out_narrow = subtract_background(
        tpf_narrow, temporal_prior=False, flag_target="halo_quality"
    )
    assert out_narrow.hdu[1].data["HALO_QUALITY"].dtype.itemsize == 4


def test_flag_target_none_and_invalid_flag_target() -> None:
    """flag_target='none' mutates neither column; invalid values raise ValueError."""
    truth = make_synthetic_tpf(n_raw=200, mode="mundey_v2", seed=3)
    tpf = truth.tpf
    ep = slice(120, 132)
    tpf.hdu[1].data["FLUX"][ep] += EXCESS[:, None, None]
    q_before = np.array(tpf.hdu[1].data["QUALITY"])

    out, diag = subtract_background(tpf, flag_target="none", return_diagnostics=True)
    assert diag.temporal is not None and diag.temporal.detected is not None
    assert diag.temporal.detected[ep].all()
    np.testing.assert_array_equal(out.hdu[1].data["QUALITY"], q_before)
    assert "HALO_QUALITY" not in (n.upper() for n in out.hdu[1].data.names)
    assert out.hdu[1].header["TBTPDET"] == int(diag.temporal.detected.sum())
    assert out.hdu[1].header["TBTPBAIL"] is False

    with pytest.raises(ValueError, match="flag_target"):
        BackgroundConfig(flag_target="invalid_target")
    with pytest.raises(ValueError, match="flag_target"):
        subtract_background(tpf, flag_target="invalid_target")


def test_find_straylight_episodes_edge_cases() -> None:
    """Zero-noise, short-series, and uncappable over-cap guards behave cleanly."""
    # Constant / zero-noise series: zero detections, capped=False, zero warnings.
    n = 200
    t = 1.0 + (1.0 / 720.0) * np.arange(n)
    const = np.full((n, 2), 140.0)
    ok = np.ones(n, bool)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        det, capped = find_straylight_episodes(const, t, ok, return_capped=True)
    assert not det.any() and capped is False

    # Short time series (< 20 usable) and non-positive dt_med: silent all-False.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        det_s, cap_s = find_straylight_episodes(
            const[:15], t[:15], ok[:15], return_capped=True
        )
        det_dt, cap_dt = find_straylight_episodes(
            const, np.ones(n), ok, return_capped=True
        )
    assert not det_s.any() and cap_s is False
    assert not det_dt.any() and cap_dt is False

    # Over-cap with sig_res == 0 (flat level, jumpy coeff 1): warn, capped=True, empty.
    rng = np.random.default_rng(5)
    y_flat_lvl = np.zeros((300, 2))
    y_flat_lvl[:, 0] = 140.0
    y_flat_lvl[:, 1] = rng.normal(0.0, 0.2, size=300)
    # Periodic spikes every 20 cadences (< _MERGE_DAYS = 30 cadences) on coeff 1.
    for k in range(30, 270, 20):
        y_flat_lvl[k : k + 3, 1] += np.array([20.0, -20.0, 20.0])
    t300 = 1.0 + (1.0 / 720.0) * np.arange(300)
    with pytest.warns(UserWarning, match="cannot rank"):
        det_z, cap_z = find_straylight_episodes(
            y_flat_lvl, t300, np.ones(300, bool), return_capped=True
        )
    assert not det_z.any() and cap_z is True

    # Over-cap when max_count < _MIN_JUMPS: warn, capped=True, empty.
    y_small_cap = 140.0 + rng.normal(0.0, 0.4, size=(100, 1))
    y_small_cap[40:52, 0] += EXCESS
    t100 = 1.0 + (1.0 / 720.0) * np.arange(100)
    with pytest.warns(UserWarning, match="cannot rank"):
        det_m, cap_m = find_straylight_episodes(
            y_small_cap,
            t100,
            np.ones(100, bool),
            max_flagged_fraction=0.02,
            return_capped=True,
        )
    assert not det_m.any() and cap_m is True

    with pytest.raises(ValueError, match="max_flagged_fraction"):
        find_straylight_episodes(const, t, ok, max_flagged_fraction=0.0)
    with pytest.raises(ValueError, match="max_flagged_fraction"):
        find_straylight_episodes(const, t, ok, max_flagged_fraction=1.5)

    # Genuine flare ending 1 cadence before end of TPF is NOT discarded by ramp guard.
    y_end = 140.0 + rng.normal(0.0, 0.4, size=(400, 1))
    y_end[359:399, 0] += 100.0 * np.sin(np.linspace(0.0, np.pi, 40))
    t400 = 1.0 + 0.0014 * np.arange(400)
    det_end = find_straylight_episodes(y_end, t400, np.ones(400, bool))
    assert det_end[365:395].all()

    # Genuine flare on a strong secular zodiacal rise is NOT discarded by ramp guard.
    t_zod = 1.0 + 0.02 * np.arange(1000)
    y_zod = (
        100.0
        + 40.0 * (t_zod - t_zod[0]) / (t_zod[-1] - t_zod[0])
        + rng.normal(0.0, 0.5, size=1000)
    )[:, None]
    y_zod[200:260, 0] += 300.0 * np.sin(np.linspace(0.0, np.pi, 60)) ** 1.2
    det_zod = find_straylight_episodes(y_zod, t_zod, np.ones(1000, bool))
    assert det_zod[205:255].all()


@pytest.mark.filterwarnings("ignore:flag_target=.halo_quality.:UserWarning")
def test_skipped_temporal_prior_keeps_header_provenance_synced() -> None:
    """When detections leave < min_cadences, header still records TBTPDET/TBTPBAIL."""
    # 55 usable cadences; injecting a 12-cadence episode leaves < 50 usable cadences.
    truth = make_synthetic_tpf(
        n_raw=55, mode="mundey_v2", quality_bad_indices=(), seed=4
    )
    tpf = truth.tpf
    tpf.hdu[1].data["FLUX"][20:32] += EXCESS[:, None, None]
    out, diag = subtract_background(
        tpf, flag_target="halo_quality", return_diagnostics=True
    )
    assert diag.temporal is not None and not diag.temporal.applied
    assert diag.temporal.detected is not None and diag.temporal.detected.any()
    hdr = out.hdu[1].header
    assert hdr["TBTPRIOR"] is False
    assert "TBTPNOTE" in hdr
    assert hdr["TBTPDET"] == int(diag.temporal.detected.sum())
    assert hdr["TBTPBAIL"] is bool(diag.temporal.capped)
    hq = np.asarray(out.hdu[1].data["HALO_QUALITY"])
    assert int(((hq & HALO_STRAYLIGHT_BIT) != 0).sum()) == hdr["TBTPDET"]


# ---------------------------------------------------------------- strap columns


def _strap_scene(n_free: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat sky of 150 e/s in a 60 x 20 stamp: columns 0-13 are strap columns."""
    rng = np.random.default_rng(7)
    cube = 150.0 + rng.normal(0.0, 1.0, size=(30, 60, 20))
    pq = np.zeros((60, 20), dtype=np.uint16)
    pq[:, :14] |= np.uint16(PixelQuality.STRAP_COL)
    # The normal columns are taken by a bleed trail, except for ``n_free`` pixels.
    pq[:, 14:] |= np.uint16(PixelQuality.SAT_BLEED)
    flat = np.flatnonzero(pq == np.uint16(PixelQuality.SAT_BLEED))
    pq.flat[flat[:n_free]] = 0
    return cube, pq


def test_strap_columns_are_a_last_resort_for_the_sky() -> None:
    cube, pq = _strap_scene(n_free=17)
    strap = (pq & np.uint16(PixelQuality.STRAP_COL)) != 0
    with pytest.warns(UserWarning, match="STRAP_COL"):
        est, diag = estimate_background(
            cube, pixel_quality=pq, temporal_prior=False, halo_aware=False,
            return_diagnostics=True,
        )
    assert diag.strap_fallback
    assert (diag.bkg_mask & strap).any() and diag.bkg_mask.sum() >= 500
    assert np.abs(np.asarray(est.bkg) - 150.0).max() < 1.0


def test_strap_columns_stay_out_when_there_is_enough_other_sky() -> None:
    cube, pq = _strap_scene(n_free=300)
    strap = (pq & np.uint16(PixelQuality.STRAP_COL)) != 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, diag = estimate_background(
            cube, pixel_quality=pq, temporal_prior=False, halo_aware=False,
            return_diagnostics=True,
        )
    assert not diag.strap_fallback
    assert not (diag.bkg_mask & strap).any() and diag.bkg_mask.sum() > 200
