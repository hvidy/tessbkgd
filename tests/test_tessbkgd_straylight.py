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

import tessbkgd.temporal as temporal_module
from conftest import make_synthetic_tpf
from tessbkgd import PixelQuality, estimate_background, subtract_background
from tessbkgd.temporal import DETECTED_STRAYLIGHT_BIT, find_straylight_episodes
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
        lambda c, t, usable: np.zeros(c.shape[0], bool),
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
