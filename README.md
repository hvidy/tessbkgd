# tessbkgd

[![Licence](http://img.shields.io/badge/license-GPLv3-blue.svg?style=flat)](http://www.gnu.org/licenses/gpl-3.0.html)
[![PyPI version](https://badge.fury.io/py/tessbkgd.svg)](https://badge.fury.io/py/tessbkgd)

Spatially and temporally varying sky background estimation for *TESS* Target Pixel Files (TPFs), Full-Frame Image (FFI) cutouts, and raw 3D flux cubes, engineered to interoperate cleanly with `lightkurve`, `mundey`, and `halophot` under the `HALOCVER = 1` FITS contract.

## Features (v2)

- **Tunable Saturated-Star Exclusion Zones & Dark-Cadence Masking**: Excludes `PixelQuality` flags (`STRAP_COL | SAT_BLEED | SMEAR_UNRESOLVED | SOURCE_MASK`), dead constant-zero edges (without biasing zero-mean or negative sky), and a user-tunable circular `exclusion_radius` (default `15.0` px) around saturated star cores (`>= 7.5e4 e-/s` or `SAT_BLEED`) plus a `±2`-column lateral bleed buffer. Supports optional WCS `(ra, dec, mag)` catalogues (`catalog_table`, with `gaia_sources` alias) with automatic proper-motion propagation, and emits a `UserWarning` whenever fitted background correlates strongly with target aperture flux (`|r| > 0.5`) or fewer than `20` sky pixels survive.
- **Anisotropic 2D Chebyshev Basis & Per-Axis Curvature Guards**: Supports `order` as an integer (`0..3`), string (`'pedestal'`, `'linear'`, `'quadratic'`, `'cubic'`), or `(order_y, order_x)` pair. When `order=None`, defaults independently per axis (`2 if axis >= 40 else 1`), so tall bright-star strips (e.g. `1287x11`, `135x25`) default to `(2, 1)` (quadratic vertical sky profile, linear horizontal tilt). Wide interior gaps (`> 50%`) and rank guards downgrade per axis and always emit a `UserWarning` when `effective_order != requested_order`.
- **Halo-Aware Sky Selection**: Around a saturated star the stamp's median image is fitted with $m(r) = A r^{-\alpha} + B$ ($B$ is the sky). A pixel may be sky only where $A r^{-\alpha} < \epsilon_\mathrm{sky} B$ (`eps_sky`, default `0.1`), so the fixed `exclusion_radius` is now a *minimum* and the halo is no longer fitted as sky. The fit (`A`, `alpha`, `B`, the sky radius and the range of sky pixels) is recorded in the PIXELS header (`TBHALO*`, `TBSKYRAD`, `TBSKYN`, `TBSKYR0/1`); if it fails the fixed radius is used with a `UserWarning` (`TBHALOFB = True`). `halo_aware=False` restores the fixed radius.
- **No Unsupported Extrapolation**: With a saturated star the polynomial order is capped to what the sky pixels constrain *at the star*: if the sky pixels do not lie on both sides of the star along both axes the fit is a constant per cadence; otherwise each axis is limited to the number of distinct sky rows (columns) on its thinner side (`BKG_ORD` / `TBORDCAP` record this). If halo-aware selection leaves no sky pixel, `NoSkyPixelsError` is raised: use a wider cutout, raise `eps_sky`, or pass `sky_level=` (and `sky_level_err=`) to subtract a sky level you supply.
- **Temporal Prior (default on)**: The per-cadence robust fit stays the measurement. A Matern-3/2 state-space model (Kalman filter + RTS smoother, amplitude and timescale per coefficient by maximum likelihood, measurement covariance from the per-cadence `BKG_CHOL`, gaps handled by time steps) smooths each coefficient over cadences, removing the high-frequency noise of the per-cadence fit while following real ramps. Cadences more than $5\sigma$ from the prediction are gated and re-interpolated; cadences with `QUALITY` stray-light bits (2048, 4096) are left out of the fit and keep their per-cadence estimate. Scattered-light episodes that carry no such bit are found from the data (`find_straylight_episodes`: clusters of large cadence-to-cadence steps, or a sky level far above its running lower quartile, in robust sigmas of the quiet data, padded by half an hour); they are treated the same way, so the hyperparameters are fitted on quiet cadences only, and they are flagged in the product by setting `QUALITY` bit 4096 on them (`TBTPDET` counts them) so that downstream code can drop them. `flag_target="halo_quality"` writes bit `HALO_STRAYLIGHT_BIT` (65536) to a separate `HALO_QUALITY` column instead and leaves `QUALITY` alone (halophot does not read that column, so those cadences are kept unless you mask them, and a `UserWarning` says so; for halophot keep the default `"quality"`), and `flag_target="none"` writes no flag. At most `max_flagged_fraction` (default 0.5) of the usable cadences are flagged; beyond that a `UserWarning` is raised and only the highest-excess cadences are flagged (`TBTPBAIL = True`), but every detected glare cadence, flagged or not, stays out of the temporal fit and keeps its own estimate (`TBTPRAW` detected, `TBTPMAX` the cap, `TBTPOVER` the part over the cap). **What the detector cannot do:** it assumes a mostly quiet sector. Its robust scatter and its 3-day running lower quartile degrade as the glare fraction grows, and when more than half of a sector is glare, or a single episode lasts longer than about 2 days, it can fail to see the glare at all, with no warning and `TBTPBAIL = False`. For such sectors compare `TBTPRAW` with what you expect and look at the background light curve. `FLUX_BKG`, `FLUX_BKG_ERR` and `BKG_CHOL` come from the smoothed state (which already contains the column-smear noise, so it is not added twice inside `tessbkgd`). Skipped, with `TBTPNOTE` saying why, for fewer than 50 usable cadences or when no `TIME` is available (pass `time=` to `estimate_background` for raw arrays). `temporal_prior=False` gives the independent per-cadence output.
- **Median-Seeded `@in_float64` JAX Huber–Tukey IRLS & Exact HC2 Sandwich Covariance**: Seeds IRLS from the spatial median pedestal (immune to high-leverage corner outlier clusters; this seed is itself a Huber-weighted solve), runs 7 further convex Huber steps (8 Huber solves in all, $c_H = 1.345$) plus 2 curvature-guarded Tukey biweight steps ($c_B = 4.685$) in bounded-RAM cadence chunks, and computes the exact $P \times P$ HC2 Huber–Street–Carroll–Ruppert matrix sandwich covariance with $(1 - h_{ii})^{-1}$ leverage scaling.
- **Visual Diagnostics & CLI**: Built-in 4-panel `plot_diagnostics(tpf, result)` (and `diag.plot(tpf)`) plus the `tessbkgd` command-line interface.

## Installation

Requires Python `>= 3.11`:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
import lightkurve as lk
import tessbkgd

tpf = lk.read("tess...-s_tp.fits")

# Fit and subtract an anisotropic 2D Chebyshev background without mutating tpf:
clean_tpf, diag = tessbkgd.subtract_background(
    tpf,
    order=None,            # auto per axis: (2, 1) on tall strips, (2, 2) on >=40x40
    exclusion_radius=15.0, # circular exclusion around saturated cores
    catalog_table=None,    # optional Astropy Table / dict / (N, 3) array (alias: gaia_sources)
    return_diagnostics=True,
)

# Inspect 4-panel diagnostics (median image + mask, model, RdBu_r z-score residuals, r):
fig, axes = diag.plot(tpf, save_path="bkg_diagnostics.png")

# Estimate background on a TPF or a raw 3D NumPy array (n_cad, ny, nx):
est = tessbkgd.estimate_background(tpf)
est_raw = tessbkgd.estimate_background(flux_cube_3d, order=(2, 1))
```

### Command-Line Interface

```bash
tessbkgd input_tpf.fits -o clean_tpf.fits --order 2,1 --exclusion-radius 15 --plot diag.png --overwrite
```

Stray-light options: `--flag-target {quality,halo_quality,none}` (where detected episodes are flagged; default `quality`) and `--max-flagged-fraction F` (cap on the flagged fraction, default 0.5).

### Legacy `bkgd_tpf` Shim (Deprecated)

`tessbkgd.bkgd_tpf` remains available as a deprecated compatibility subclass delegating onto the v2 solver and emitting `DeprecationWarning`:

```python
tpf.__class__ = tessbkgd.bkgd_tpf
bkgd, bkgd_mask = tpf.subtract_bkgd(order="linear")
```

## Public API (`tessbkgd.__all__`)

`tessbkgd` exports a concise 11-symbol public namespace:

- `subtract_background`, `estimate_background`, `plot_diagnostics`
- `BackgroundConfig`, `BackgroundEstimate`, `BackgroundDiagnostics`, `PixelQuality`
- `HALO_STRAYLIGHT_BIT` (65536, `HALO_QUALITY`), `DETECTED_STRAYLIGHT_BIT` (4096, `QUALITY`)
- `bkgd_tpf` (deprecated), `__version__`

Low-level `HALOCVER = 1` FITS contract helpers (`BkgCovariance`, `read_bkgsub_state`, `read_smear_err`, `read_bkg_covariance`, `write_tessbkgd_provenance`, `pack_bkg_chol`, `unpack_bkg_chol`, `resolve_cache_dir`) and local 64-bit JAX helpers (`in_float64`, `run_in`, `cast_tree`) live in `tessbkgd._contract` and `tessbkgd._precision`.
