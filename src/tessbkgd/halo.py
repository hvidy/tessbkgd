"""Halo-aware sky selection around a saturated star.

A bright star's wings follow roughly ``A r**-alpha`` out to tens of pixels, so a
fixed exclusion radius lets halo light into the "sky" pixels and the background
is over-subtracted.  Here we fit the stamp's median image with

    m(r) = A r**-alpha + B

(``B`` is the sky level) and call a pixel sky only where the halo is below
``eps_sky * B``.  The fixed ``exclusion_radius`` is kept as a minimum.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

_ALPHA_GRID = np.arange(0.8, 5.0001, 0.05)
_HUBER_C = 1.345
_MODEL_FRACTION = 0.15  # fractional misfit allowed (diffraction spikes, PSF shape)
_NOISE_FRACTION = 0.01  # absolute noise floor, as a fraction of the sky level
_MIN_FIT_PIXELS = 30
_MIN_RADIAL_RANGE = 2.0


@dataclass(frozen=True)
class HaloFit:
    """Result of the radial halo fit (``ok`` is False when the fit is unusable)."""

    ok: bool
    message: str
    centre: tuple[float, float]  # (row, col) of the saturated star
    amplitude: float = float("nan")  # A, e/s at r = 1 px
    alpha: float = float("nan")
    sky: float = float("nan")  # B, e/s per pixel
    eps_sky: float = 0.1
    sky_radius: float = float("nan")  # radius where A r^-alpha = eps_sky * B
    r_min: float = float("nan")  # inner edge of the pixels used in the fit
    n_fit: int = 0


def halo_sky_radius(
    amplitude: float, alpha: float, sky: float, eps_sky: float
) -> float:
    """Radius (px) beyond which the halo ``A r**-alpha`` is below ``eps_sky * sky``."""
    return float((amplitude / (eps_sky * sky)) ** (1.0 / alpha))


def _huber_cost(u: np.ndarray) -> float:
    a = np.abs(u)
    quad = 0.5 * u * u
    lin = _HUBER_C * a - 0.5 * _HUBER_C**2
    return float(np.sum(np.where(a <= _HUBER_C, quad, lin)))


def _fit_amplitude_and_sky(
    alpha: float, r: np.ndarray, m: np.ndarray, scale: np.ndarray
) -> tuple[float, float, float]:
    """Huber-robust weighted fit of ``m = A r**-alpha + B`` at fixed ``alpha``."""
    x = r ** (-alpha)
    design = np.column_stack([x, np.ones_like(x)])
    w = 1.0 / scale**2
    coef = np.array([0.0, float(np.median(m))])
    for _ in range(12):
        u = (m - design @ coef) / scale
        wh = w * np.minimum(1.0, _HUBER_C / np.maximum(np.abs(u), 1e-12))
        gram = design.T @ (design * wh[:, None])
        try:
            coef = np.linalg.solve(gram, design.T @ (wh * m))
        except np.linalg.LinAlgError:
            break
    cost = _huber_cost((m - design @ coef) / scale)
    return float(coef[0]), float(coef[1]), cost


def fit_halo_profile(
    median_image: np.ndarray,
    valid: np.ndarray,
    centre: tuple[float, float],
    r_min: float,
    eps_sky: float = 0.1,
) -> HaloFit:
    """Fit ``A r**-alpha + B`` to the valid pixels of ``median_image`` (r > r_min)."""
    ny, nx = median_image.shape
    rr, cc = np.indices((ny, nx), dtype=np.float64)
    r_all = np.hypot(rr - centre[0], cc - centre[1])
    sel = np.asarray(valid, dtype=bool) & np.isfinite(median_image) & (r_all >= r_min)
    n = int(np.count_nonzero(sel))

    def fail(msg: str) -> HaloFit:
        return HaloFit(False, msg, centre, eps_sky=eps_sky, r_min=r_min, n_fit=n)

    if n < _MIN_FIT_PIXELS:
        return fail(
            f"only {n} usable pixels beyond {r_min:g} px (need {_MIN_FIT_PIXELS})"
        )
    r, m = r_all[sel], median_image[sel].astype(np.float64)
    if r.max() < _MIN_RADIAL_RANGE * r.min():
        return fail("pixels span too small a range of radius to separate halo from sky")

    # Pixel-to-pixel scatter is dominated by PSF structure near the star and by
    # noise far from it, so the scale mixes a fractional model error with a floor.
    far = m[r >= np.percentile(r, 75.0)]
    sky_guess = float(np.percentile(far, 25.0))
    floor = max(_NOISE_FRACTION * abs(sky_guess), 1e-3)
    scale = np.sqrt(floor**2 + (_MODEL_FRACTION * np.maximum(m, 0.0)) ** 2)

    costs = np.array([_fit_amplitude_and_sky(a, r, m, scale)[2] for a in _ALPHA_GRID])
    k = int(np.argmin(costs))
    lo, hi = _ALPHA_GRID[max(k - 1, 0)], _ALPHA_GRID[min(k + 1, _ALPHA_GRID.size - 1)]
    opt = minimize_scalar(
        lambda a: _fit_amplitude_and_sky(a, r, m, scale)[2],
        bounds=(lo, hi), method="bounded",
    )
    alpha = float(opt.x)
    amp, sky, _ = _fit_amplitude_and_sky(alpha, r, m, scale)

    if k in (0, _ALPHA_GRID.size - 1):
        return fail(f"halo exponent hit the search limit ({alpha:.2f})")
    if not (np.isfinite(amp) and np.isfinite(sky)) or sky <= 0.0:
        return fail(f"non-positive sky level B = {sky:.3g} e/s")
    amp = max(amp, 0.0)
    if amp == 0.0:
        return HaloFit(
            True, "no radial halo detected", centre, 0.0, alpha, sky, eps_sky,
            float(r_min), float(r_min), n,
        )
    r_sky = max(halo_sky_radius(amp, alpha, sky, eps_sky), float(r_min))
    return HaloFit(True, "ok", centre, amp, alpha, sky, eps_sky, r_sky, float(r_min), n)
