"""Temporal prior for the background: a Matern-3/2 state-space smoother.

The per-cadence robust fit gives, at every cadence ``t``, Chebyshev coefficients
``y_t`` and their covariance ``R_t``.  The sky itself is smooth in time, so most
of the scatter in ``y_t`` is estimation noise.  We treat each coefficient as

    y_t = f(t) + noise_t,   noise_t ~ N(0, R_t),   f ~ Matern-3/2 GP(mu, sigma, ell)

and solve it exactly as a linear-Gaussian state space model (state = value and
slope of ``f``): a Kalman filter followed by the Rauch-Tung-Striebel smoother.
Time steps may be uneven, so gaps just mean longer steps.

* ``sigma`` and ``ell`` of each coefficient are set by maximum likelihood, using
  that coefficient's marginal variance (the diagonal of ``R_t``).
* Cadences whose one-step-ahead innovation exceeds ``gate_sigma`` are treated as
  missing in a second pass.
* Stray-light cadences are kept out of the fit and out of the smoother; they keep
  their own per-cadence estimate.  They are the cadences with the TESS stray-light
  quality bits plus episodes found in the data (``find_straylight_episodes``):
  during scattered-light episodes the sky changes by tens of e/s per cadence, where
  the quiet sky changes by well under 1 e/s, and a spatially constant background
  is not a good model.  Fitting the hyperparameters on these episodes would make
  the prior far too loose for the quiet 96 per cent of the data.
* The final joint smoother uses the full ``R_t`` and returns the posterior mean
  and covariance of the coefficients, which replace the per-cadence values.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import label, percentile_filter
from scipy.optimize import minimize

from ._precision import in_float64
from .solver import _psd_lower_cholesky_batch

STRAYLIGHT_QUALITY_BITS = 2048 | 4096  # TESS "Straylight" and "Straylight2"
DETECTED_STRAYLIGHT_BIT = 4096  # set in QUALITY on episodes found in the data
HALO_STRAYLIGHT_BIT: int = 1 << 16  # 65536; non-colliding bit for HALO_QUALITY
_SQRT3 = math.sqrt(3.0)
_MAX_FIT_POINTS = 4000  # hyperparameters are fitted on at most this many cadences
_LOG_SIGMA_BOUNDS = (math.log(1e-3), math.log(1e3))  # in units of the data scatter

# Stray-light episode detection (all thresholds are in robust sigmas of the quiet
# data, so they scale with the noise of the stamp):
_RATE_SIGMA = 8.0  # a cadence-to-cadence step this many sigma above the typical step
_MIN_JUMPS = 3  # an episode needs at least this many such steps (a single spike has 2)
_MERGE_DAYS = 1.0 / 24.0  # steps closer than this belong to one episode ...
_MERGE_CADENCES = 3  # ... or than this many cadences, if that is longer
_PAD_DAYS = 1.0 / 48.0  # flag this much either side of an episode (>= 1 cadence)
_LEVEL_SIGMA = 8.0  # level this far above the quiet baseline
_BASELINE_DAYS = 3.0  # window of the running lower quartile (the quiet baseline)
_MAX_FLAGGED_FRACTION = 0.50  # cap flagged episodes at 50% of usable cadences


@dataclass(frozen=True)
class TemporalPriorResult:
    """Smoothed coefficients and what the smoother did."""

    applied: bool
    reason: str
    coeffs: np.ndarray  # (T, P) smoothed (the input when not applied)
    chol: np.ndarray  # (T, P, P) lower Cholesky of the posterior covariance
    amplitude: np.ndarray  # (P,) Matern amplitude, coefficient units
    timescale: np.ndarray  # (P,) Matern length scale, same units as ``time``
    used: np.ndarray  # (T,) cadence was a measurement in the smoother
    gated: np.ndarray  # (T,) rejected by the innovation gate
    flagged: np.ndarray  # (T,) stray light: kept the per-cadence estimate
    n_fit: int = 0
    detected: np.ndarray | None = None  # (T,) flagged by the data, not by QUALITY
    capped: bool = False  # True when flagged fraction hit max_flagged_fraction
    # (T,) every cadence the detector called glare (outside QUALITY), written or not;
    # ``detected`` is the part of it within the cap, i.e. the flags that are written.
    raw_detected: np.ndarray | None = None
    max_flagged_fraction: float = _MAX_FLAGGED_FRACTION  # the cap that was applied


# --------------------------------------------------------------------------
# Matern-3/2 as a linear SDE: state x = (f, df/dt), lam = sqrt(3) / ell.
# --------------------------------------------------------------------------
def _transition(dt: jax.Array, sig: jax.Array, lam: jax.Array):
    """Exact ``A (P,2,2)`` and process noise ``Q (P,2,2)`` over a step ``dt``."""
    a = lam * dt
    e = jnp.exp(-a)
    e2 = e * e
    row0 = jnp.stack([e * (1.0 + a), e * dt * jnp.ones_like(a)], axis=-1)
    row1 = jnp.stack([-e * lam * a, e * (1.0 - a)], axis=-1)
    amat = jnp.stack([row0, row1], axis=-2)
    # 1 - exp(-2a)(1 + 2a + 2a^2) is the regularised incomplete gamma P(3, 2a),
    # which stays accurate when a is tiny (cadence much shorter than ell).
    f = jax.scipy.special.gammainc(3.0, 2.0 * a)
    g = 1.0 - e2 * (1.0 - 2.0 * a + 2.0 * a * a)
    s2 = sig * sig
    q11, q12, q22 = s2 * f, 2.0 * e2 * s2 * lam * a * a, s2 * lam * lam * g
    qmat = jnp.stack(
        [jnp.stack([q11, q12], axis=-1), jnp.stack([q12, q22], axis=-1)], axis=-2
    )
    return amat, qmat


def _block_diag(blocks: jax.Array) -> jax.Array:
    """``(P,2,2)`` -> ``(2P,2P)`` block-diagonal matrix."""
    p = blocks.shape[0]
    return jnp.einsum("pij,pq->piqj", blocks, jnp.eye(p)).reshape(2 * p, 2 * p)


def _kalman_filter(y, r, obs, dt, sig, lam):
    """Forward filter; returns log-likelihood and per-step arrays for smoothing."""
    p = y.shape[1]
    h = jnp.zeros((p, 2 * p)).at[jnp.arange(p), 2 * jnp.arange(p)].set(1.0)
    eye2p = jnp.eye(2 * p)
    # Stationary prior covariance of (f, df/dt): diag(sigma^2, lam^2 sigma^2).
    pinf_blocks = jnp.zeros((p, 2, 2)).at[:, 0, 0].set(sig * sig)
    pinf = _block_diag(pinf_blocks.at[:, 1, 1].set(lam * lam * sig * sig))

    def step(carry, inp):
        m, c, ll = carry
        y_t, r_t, ob, dt_t = inp
        amat, qmat = _transition(dt_t, sig, lam)
        a_full, q_full = _block_diag(amat), _block_diag(qmat)
        mp = a_full @ m
        cp = a_full @ c @ a_full.T + q_full
        s_mat = h @ cp @ h.T + r_t
        nu = y_t - h @ mp
        chol = jnp.linalg.cholesky(s_mat)
        gain = jax.scipy.linalg.cho_solve((chol, True), h @ cp).T
        mf = mp + gain @ nu
        ikh = eye2p - gain @ h
        cf = ikh @ cp @ ikh.T + gain @ r_t @ gain.T
        quad = nu @ jax.scipy.linalg.cho_solve((chol, True), nu)
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        ll_t = -0.5 * (quad + logdet + p * math.log(2.0 * math.pi))
        m_new, c_new = jnp.where(ob, mf, mp), jnp.where(ob, cf, cp)
        z = nu / jnp.sqrt(jnp.diag(s_mat))
        return (m_new, c_new, ll + jnp.where(ob, ll_t, 0.0)), (mp, cp, m_new, c_new, z)

    init = (jnp.zeros(2 * p), pinf, 0.0)
    (_, _, loglik), out = jax.lax.scan(step, init, (y, r, obs, dt))
    return loglik, out


def _rts_smoother(mp, cp, mf, cf, dt, sig, lam):
    """Backward pass: smoothed means ``(T,2P)`` and covariances ``(T,2P,2P)``."""
    jitter = 1e-12 * jnp.eye(cp.shape[-1])

    def step(carry, inp):
        ms_n, cs_n = carry
        mf_t, cf_t, mp_n, cp_n, dt_n = inp
        amat, _ = _transition(dt_n, sig, lam)
        a_full = _block_diag(amat)
        scale = jnp.trace(cp_n) / cp_n.shape[0]
        gain = jnp.linalg.solve(cp_n + scale * jitter, a_full @ cf_t).T
        ms = mf_t + gain @ (ms_n - mp_n)
        cs = cf_t + gain @ (cs_n - cp_n) @ gain.T
        return (ms, cs), (ms, cs)

    inputs = (mf[:-1], cf[:-1], mp[1:], cp[1:], dt[1:])
    _, (ms, cs) = jax.lax.scan(step, (mf[-1], cf[-1]), inputs, reverse=True)
    return jnp.concatenate([ms, mf[-1:]]), jnp.concatenate([cs, cf[-1:]])


@jax.jit
def _neg_loglik(theta, y, r, obs, dt):
    sig = jnp.exp(theta[:1])
    lam = _SQRT3 / jnp.exp(theta[1:])
    return -_kalman_filter(y[:, None], r[:, None, None], obs, dt, sig, lam)[0]


_neg_loglik_and_grad = jax.jit(jax.value_and_grad(_neg_loglik))


@jax.jit
def _innovations(theta, y, r, obs, dt):
    sig = jnp.exp(theta[:1])
    lam = _SQRT3 / jnp.exp(theta[1:])
    return _kalman_filter(y[:, None], r[:, None, None], obs, dt, sig, lam)[1][4][:, 0]


@jax.jit
def _smooth_joint(y, r, obs, dt, sig, lam):
    _, (mp, cp, mf, cf, _) = _kalman_filter(y, r, obs, dt, sig, lam)
    return _rts_smoother(mp, cp, mf, cf, dt, sig, lam)


# --------------------------------------------------------------------------
# Stray-light episodes
# --------------------------------------------------------------------------
def _robust_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0
    return float(1.482602218505602 * np.median(np.abs(x - np.median(x))))


def _is_one_way_plateau(
    level: np.ndarray, base: np.ndarray, lo: int, hi: int, thr_level: float
) -> bool:
    """True when a level run ended solely because ``base`` caught up to a plateau."""
    if level.size - 1 - hi < _MIN_JUMPS:
        return False
    post = level[hi + 1 : hi + 1 + _MIN_JUMPS]
    run_med = float(np.median(level[lo : hi + 1]))
    post_med = float(np.median(post))
    base_climb = float(base[hi + 1] - base[lo])
    return (
        base_climb > thr_level
        and (run_med - post_med) <= thr_level
        and float(np.min(post) - base[lo]) > thr_level
    )


def _quiet_baseline(level: np.ndarray, dt_med: float) -> np.ndarray:
    """Running lower quartile of the sky level (``_BASELINE_DAYS`` wide).

    Scattered light only ever adds to the sky, so a low percentile follows the quiet
    sky even through an episode that lasts a day or so; the median would not.
    """
    n = max(3, int(round(_BASELINE_DAYS / dt_med)) | 1)
    return percentile_filter(level, 25.0, size=min(n, level.size), mode="nearest")


def _runs_at_least(mask: np.ndarray, n_min: int) -> np.ndarray:
    """Keep only the runs of True that are at least ``n_min`` long."""
    lab, n_lab = label(mask)
    if n_lab == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= n_min
    keep[0] = False
    return keep[lab]


def find_straylight_episodes(
    coeffs: np.ndarray,
    time: np.ndarray,
    usable: np.ndarray,
    *,
    max_flagged_fraction: float = _MAX_FLAGGED_FRACTION,
    return_capped: bool = False,
    return_raw: bool = False,
) -> np.ndarray | tuple[np.ndarray, bool] | tuple[np.ndarray, bool, np.ndarray]:
    """Cadences inside scattered-light episodes, found from the coefficients alone.

    The quiet sky changes by a small fraction of an e/s per cadence (the scatter of
    the step is just the measurement noise).  During an episode the level climbs or
    falls by several e/s per cadence for a while and sits hundreds of e/s above the
    quiet sky in between.  Two tests, each in robust sigmas of the quiet data, are
    combined:

    * rate: a cluster of at least ``_MIN_JUMPS`` cadence-to-cadence steps larger
      than ``_RATE_SIGMA`` times the robust scatter of the steps, in any
      coefficient.  (A single spike makes two steps and is left to the innovation
      gate.)
    * level: the sky level (coefficient 0) at least ``_LEVEL_SIGMA`` robust sigmas
      above its running lower quartile, for ``_MIN_JUMPS`` cadences in a row.

    Each flagged stretch is padded by ``_PAD_DAYS`` (at least one cadence).
    ``coeffs`` is ``(T, P)``, ``time`` is increasing and ``usable`` marks the
    cadences that may be examined.  Returns a boolean ``(T,)`` array (or
    ``(mask, capped)`` when ``return_capped=True``, or ``(mask, capped, raw)`` when
    ``return_raw=True``).  When more than
    ``max_flagged_fraction`` of usable cadences would be flagged, the mask is
    capped to the ``floor(max_flagged_fraction * n_usable)`` highest-excess
    flagged cadences with a ``UserWarning`` instead of silently returning all
    False; it returns all False (still warning and setting ``capped=True``) only
    when the cap is smaller than ``_MIN_JUMPS`` or the level residual has zero
    robust scatter.  ``raw`` is every cadence detected as glare before the cap: the
    cap limits how many flags are written, not what counts as glare, so a caller
    fitting the quiet sky must keep all of ``raw`` out of it.
    """
    if not (math.isfinite(max_flagged_fraction) and 0.0 < max_flagged_fraction <= 1.0):
        raise ValueError(
            f"max_flagged_fraction must be finite and in (0, 1], "
            f"got {max_flagged_fraction!r}."
        )
    n = coeffs.shape[0]
    out = np.zeros(n, bool)
    idx = np.flatnonzero(usable)
    def result(mask, flag, raw):
        if return_raw:
            return mask, flag, raw
        return (mask, flag) if return_capped else mask

    if idx.size < 20:
        return result(out, False, out.copy())
    t, y = time[idx], coeffs[idx]
    dts = np.diff(t)
    dt_med = float(np.median(dts[dts > 0])) if np.any(dts > 0) else 0.0
    if dt_med <= 0.0:
        return result(out, False, out.copy())
    merge = max(_MERGE_DAYS, _MERGE_CADENCES * dt_med)
    pad = max(_PAD_DAYS, dt_med)
    ep = np.zeros(idx.size, bool)

    # Rate: clusters of large steps (not across data gaps).
    contiguous = (dts > 0) & (dts <= 1.5 * dt_med)
    step = np.diff(y, axis=0)
    sig_step = np.array(
        [_robust_sigma(step[contiguous, k]) for k in range(y.shape[1])]
    )
    thr = _RATE_SIGMA * np.where(sig_step > 0.0, sig_step, np.inf)
    jump = contiguous & np.any(np.abs(step) > thr, axis=1)
    if int(np.count_nonzero(jump)) >= _MIN_JUMPS:
        tj = 0.5 * (t[:-1] + t[1:])[jump]
        cluster = np.concatenate([[0], np.cumsum(np.diff(tj) > merge)])
        for c in np.unique(cluster):
            tc = tj[cluster == c]
            if tc.size >= _MIN_JUMPS:
                ep |= (t >= tc.min() - pad) & (t <= tc.max() + pad)

    # Level: far above the quiet baseline of the sky level.
    level = y[:, 0]
    base = _quiet_baseline(level, dt_med)
    res = level - base
    sig_res = _robust_sigma(res)
    if sig_res > 0.0:
        thr_level = float(np.median(res)) + _LEVEL_SIGMA * sig_res
        high = _runs_at_least(res > thr_level, _MIN_JUMPS)
        for lo, hi in zip(*_run_edges(high), strict=True):
            if _is_one_way_plateau(level, base, int(lo), int(hi), thr_level):
                continue
            ep |= (t >= t[lo] - pad) & (t <= t[hi] + pad)

    raw = np.zeros(n, bool)
    raw[idx[ep]] = True
    capped = False
    n_ep = int(np.count_nonzero(ep))
    max_count = int(math.floor(max_flagged_fraction * idx.size))
    if n_ep > max_count:
        capped = True
        frac = n_ep / idx.size
        if max_count >= _MIN_JUMPS and sig_res > 0.0:
            ep_idx = np.flatnonzero(ep)
            ep_res = np.where(np.isfinite(res[ep_idx]), res[ep_idx], -np.inf)
            top = ep_idx[np.argsort(-ep_res, kind="stable")[:max_count]]
            ep = np.zeros_like(ep)
            ep[top] = True
            warnings.warn(
                f"Stray-light episode detector flagged {n_ep}/{idx.size} "
                f"({frac:.1%}) usable cadences (> {max_flagged_fraction:.0%}); "
                f"capping to top {max_count} highest-excess cadences.",
                UserWarning,
                stacklevel=2,
            )
        else:
            ep[:] = False
            warnings.warn(
                f"Stray-light episode detector flagged {n_ep}/{idx.size} "
                f"({frac:.1%}) usable cadences (> {max_flagged_fraction:.0%}), "
                f"but cannot rank top {max_count} cadences "
                f"(min {_MIN_JUMPS}, sig_res={sig_res:.3g}); "
                "returning no detected stray-light episodes.",
                UserWarning,
                stacklevel=2,
            )
    out[idx[ep]] = True
    return result(out, capped, raw)


def _run_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First and last index of every run of True."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1


# --------------------------------------------------------------------------
# NumPy glue
# --------------------------------------------------------------------------
def _fit_one(y, r, obs, dt, ell_lo, ell_hi, span):
    """Maximum-likelihood ``(sigma, ell)`` for one normalised coefficient."""
    idx = np.flatnonzero(obs)
    if idx.size > _MAX_FIT_POINTS:
        idx = idx[:: math.ceil(idx.size / _MAX_FIT_POINTS)]
    # Keep real time spacing between the retained cadences.
    t_fit = np.cumsum(dt)[idx]
    dt_fit = np.diff(t_fit, prepend=t_fit[0])
    yf, rf = jnp.asarray(y[idx]), jnp.asarray(r[idx])
    of, df = jnp.asarray(np.ones(idx.size, dtype=bool)), jnp.asarray(dt_fit)

    bounds = [_LOG_SIGMA_BOUNDS, (math.log(ell_lo), math.log(ell_hi))]

    def fun(th):
        v, g = _neg_loglik_and_grad(jnp.asarray(th), yf, rf, of, df)
        return float(v), np.asarray(g, dtype=np.float64)

    best = None
    for ell0 in (0.3 * span, 0.03 * span):
        x0 = np.array([0.0, math.log(min(max(ell0, ell_lo * 1.5), ell_hi / 1.5))])
        res = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return float(np.exp(best.x[0])), float(np.exp(best.x[1]))


@in_float64
def smooth_coefficients(
    coeffs: np.ndarray, chol: np.ndarray, time: np.ndarray | None, *,
    smear_chol: np.ndarray | None = None, usable: np.ndarray | None = None,
    flagged: np.ndarray | None = None, gate_sigma: float = 5.0,
    min_cadences: int = 50, max_flagged_fraction: float = _MAX_FLAGGED_FRACTION,
) -> TemporalPriorResult:
    """Smooth per-cadence coefficients in time (see the module docstring).

    ``usable`` marks cadences allowed to act as measurements (default: all with
    finite coefficients); ``flagged`` marks stray-light cadences, which are not
    smoothed and keep their input values.  Stray-light episodes found in the data
    are added to them: ``result.flagged`` is the union and ``result.detected`` the
    part that only the data revealed and that is within ``max_flagged_fraction``
    (the flags that get written).  Glare cadences beyond that cap are not flagged
    but are still glare: they are kept out of the measurements and keep their own
    estimate, so they cannot leak into the smoother (``result.raw_detected`` has
    every detected cadence).
    """
    y_in = np.asarray(coeffs, dtype=np.float64)
    n, p = y_in.shape
    flagged = np.zeros(n, bool) if flagged is None else np.asarray(flagged, bool)
    chol_in = np.asarray(chol, dtype=np.float64)
    detected = np.zeros(n, bool)
    raw_detected = np.zeros(n, bool)
    capped = False

    def skip(reason: str, used=None) -> TemporalPriorResult:
        z = np.zeros(n, bool)
        return TemporalPriorResult(
            False, reason, y_in, chol_in, np.full(p, np.nan), np.full(p, np.nan),
            z if used is None else used, z.copy(), flagged, 0, detected,
            capped=capped, raw_detected=raw_detected,
            max_flagged_fraction=max_flagged_fraction,
        )

    if time is None:
        return skip("no time stamps supplied")
    t = np.asarray(time, dtype=np.float64).copy()
    fin_t = np.isfinite(t)
    if np.count_nonzero(fin_t) < 2:
        return skip("no usable time stamps")
    t = np.interp(np.arange(n), np.flatnonzero(fin_t), t[fin_t])

    cov = np.einsum("tij,tkj->tik", chol_in, chol_in)
    if smear_chol is not None:
        sm = np.asarray(smear_chol, dtype=np.float64)
        cov = cov + np.einsum("tij,tkj->tik", sm, sm)
    ok = np.all(np.isfinite(y_in), axis=1) & np.all(np.isfinite(cov), axis=(1, 2))
    ok &= np.all(np.diagonal(cov, axis1=1, axis2=2) > 0.0, axis=1)
    if usable is not None:
        ok &= np.asarray(usable, bool)
    quality_flagged = flagged
    examine = ok & ~quality_flagged
    written, capped, raw_all = find_straylight_episodes(
        y_in, t, examine, max_flagged_fraction=max_flagged_fraction, return_raw=True
    )
    detected = written & ~quality_flagged
    raw_detected = raw_all & ~quality_flagged
    # Glare beyond the cap is not flagged, but it must not be fitted as quiet sky.
    flagged = quality_flagged | raw_detected
    meas = ok & ~flagged
    if int(np.count_nonzero(meas)) < min_cadences:
        return skip(f"fewer than {min_cadences} usable cadences", meas)

    # Normalise each coefficient to unit scatter about its median.
    off = np.median(y_in[meas], axis=0)
    diag_r = np.diagonal(cov[meas], axis1=1, axis2=2)
    mad = 1.482602218505602 * np.median(np.abs(y_in[meas] - off), axis=0)
    scale = np.maximum(mad, np.sqrt(np.median(diag_r, axis=0)))
    scale = np.where(scale > 0.0, scale, 1.0)
    yn = np.where(meas[:, None], (y_in - off) / scale, 0.0)
    rn = cov / (scale[:, None] * scale[None, :])
    rn = np.where(meas[:, None, None], rn, np.eye(p))
    rn = rn + 1e-10 * np.eye(p)

    dt = np.diff(t, prepend=t[0])
    dt = np.where(np.arange(n) == 0, 0.0, np.maximum(dt, 1e-9))
    span = float(t[-1] - t[0])
    dts = dt[1:][dt[1:] > 0]
    ell_lo = 3.0 * float(np.median(dts)) if dts.size else 1e-3
    ell_hi = max(3.0 * span, 10.0 * ell_lo)

    obs = meas.copy()
    sig = np.ones(p)
    ell = np.ones(p)
    gated = np.zeros(n, bool)
    for pass_no in range(2):
        for k in range(p):
            sig[k], ell[k] = _fit_one(
                yn[:, k], rn[:, k, k], obs, dt, ell_lo, ell_hi, span
            )
        if pass_no == 1:
            break
        z = np.zeros((n, p))
        for k in range(p):
            th = jnp.asarray(np.log([sig[k], ell[k]]))
            z[:, k] = np.asarray(
                _innovations(th, jnp.asarray(yn[:, k]), jnp.asarray(rn[:, k, k]),
                             jnp.asarray(obs), jnp.asarray(dt))
            )
        gated = obs & np.any(np.abs(z) > gate_sigma, axis=1)
        if not np.any(gated):
            break
        obs = meas & ~gated

    ms, cs = _smooth_joint(
        jnp.asarray(yn), jnp.asarray(rn), jnp.asarray(obs), jnp.asarray(dt),
        jnp.asarray(sig), jnp.asarray(_SQRT3 / ell),
    )
    ms, cs = np.asarray(ms), np.asarray(cs)
    pos = 2 * np.arange(p)
    mean = ms[:, pos] * scale + off
    cov_s = cs[:, pos][:, :, pos] * (scale[:, None] * scale[None, :])
    new_chol = _psd_lower_cholesky_batch(cov_s, np.ones(n, bool))
    if not (np.all(np.isfinite(mean)) and np.all(np.isfinite(new_chol))):
        return skip("smoother returned non-finite values", meas)

    # Stray-light cadences keep their own estimate.
    mean[flagged] = y_in[flagged]
    new_chol[flagged] = chol_in[flagged]
    return TemporalPriorResult(
        True, "ok", mean, new_chol, sig * scale, ell, obs, gated, flagged,
        int(np.count_nonzero(obs)), detected, capped=capped,
        raw_detected=raw_detected, max_flagged_fraction=max_flagged_fraction,
    )
