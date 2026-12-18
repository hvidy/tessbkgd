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
* Cadences with the stray-light quality bits are kept out of the fit and out of
  the smoother; they keep their own per-cadence estimate.
* The final joint smoother uses the full ``R_t`` and returns the posterior mean
  and covariance of the coefficients, which replace the per-cadence values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from ._precision import in_float64
from .solver import _psd_lower_cholesky_batch

STRAYLIGHT_QUALITY_BITS = 2048 | 4096  # TESS "Straylight" and "Straylight2"
_SQRT3 = math.sqrt(3.0)
_MAX_FIT_POINTS = 4000  # hyperparameters are fitted on at most this many cadences
_LOG_SIGMA_BOUNDS = (math.log(1e-3), math.log(1e3))  # in units of the data scatter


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
    min_cadences: int = 50,
) -> TemporalPriorResult:
    """Smooth per-cadence coefficients in time (see the module docstring).

    ``usable`` marks cadences allowed to act as measurements (default: all with
    finite coefficients); ``flagged`` marks stray-light cadences, which are not
    smoothed and keep their input values.
    """
    y_in = np.asarray(coeffs, dtype=np.float64)
    n, p = y_in.shape
    flagged = np.zeros(n, bool) if flagged is None else np.asarray(flagged, bool)
    chol_in = np.asarray(chol, dtype=np.float64)

    def skip(reason: str, used=None) -> TemporalPriorResult:
        z = np.zeros(n, bool)
        return TemporalPriorResult(
            False, reason, y_in, chol_in, np.full(p, np.nan), np.full(p, np.nan),
            z if used is None else used, z.copy(), flagged, 0,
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
        int(np.count_nonzero(obs)),
    )
