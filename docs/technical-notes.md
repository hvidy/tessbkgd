# Technical notes

How `tessbkgd` works, and everything it can be told to do. For the normal workflow, see the [README](../README.md). For warnings, see [Warnings, options and memory](troubleshooting.md).

`tessbkgd` estimates a sky background that varies in space and time, for *TESS* target pixel files (TPFs), full-frame image (FFI) cutouts and raw 3D flux cubes. It works with `lightkurve`, `mundey` and `halophot` under the `HALOCVER = 1` FITS contract.

## Which pixels are used as sky

### Exclusions

The sky mask leaves out:

- pixels with the `PixelQuality` flags `STRAP_COL`, `SAT_BLEED`, `SMEAR_UNRESOLVED` or `SOURCE_MASK`;
- dead constant-zero edges (without biasing zero-mean or negative sky);
- a circle of radius `exclusion_radius` (default `15.0` px) around saturated star cores (at least `7.5e4` e⁻/s, or flagged `SAT_BLEED`);
- a buffer of 2 columns on each side of `SAT_BLEED` pixels.

Pass `catalog_table` (alias `gaia_sources`) to mask catalogue stars as well. It takes `(ra, dec, mag)` and needs a celestial WCS. Proper motions are propagated to the date of the observation.

If fewer than 50 sky pixels (or 10 per fitted coefficient) remain outside the strap columns, strap pixels are admitted as sky, with a warning. Strap columns respond a few per cent differently from normal ones, so the background is then uncertain at that level.

A `UserWarning` is raised when the fitted background correlates strongly with the flux in the target aperture (`|r| > 0.5`), or when fewer than 20 sky pixels survive.

### Dropping pixels that do not look like sky

Of the pixels that survive the exclusions, a rough surface is fitted to a median of the quarter of the exposures with the darkest sky. Pixels more than 5 robust sigma below it or 3 above it are dropped, and so are pixels whose scatter in time is anomalous. So not every pixel outside the circle is used.

### Halo-aware selection

Around a saturated star, the median image of the stamp is fitted with $m(r) = A r^{-\alpha} + B$, where $B$ is the sky. A pixel may be sky only where $A r^{-\alpha} < \epsilon_\mathrm{sky} B$ (`eps_sky`, default `0.1`). The fixed `exclusion_radius` is therefore a *minimum*. Some halo, below that limit, stays in the sky pixels. The fit needs pixels out to at least twice `exclusion_radius` (30 px) from the star.

The fit (`A`, `alpha`, `B`, the sky radius and the range of sky pixels) is recorded in the `PIXELS` header (`TBHALO*`, `TBSKYRAD`, `TBSKYN`, `TBSKYR0/1`). If the fit fails, the fixed radius is used, with a `UserWarning` and `TBHALOFB = True`. `halo_aware=False` restores the fixed radius.

## The sky model

### Polynomial order

The sky at each cadence is a 2D Chebyshev polynomial, which may have a different order along each axis. `order` accepts an integer (`0` to `3`), a name (`'pedestal'`, `'linear'`, `'quadratic'`, `'cubic'`) or a pair `(order_y, order_x)`.

With `order=None`, each axis defaults on its own: 2 if the axis has at least 40 pixels, otherwise 1. Tall bright-star strips (for example `1287x11` or `135x25`) therefore default to `(2, 1)`: a quadratic sky up the columns and a linear tilt across them.

Wide interior gaps (more than 50%) and rank guards lower the order per axis. A `UserWarning` is raised whenever the order used differs from the order requested.

### No unsupported extrapolation

With a saturated star, the order is capped to what the sky pixels constrain *at the star*. If the sky pixels do not lie on both sides of the star along both axes, the fit is a constant at each cadence. Otherwise each axis is limited to the number of distinct sky rows (or columns) on its thinner side. `BKG_ORD` and `TBORDCAP` record this.

If halo-aware selection leaves fewer than 3 sky pixels, although the fixed radius alone would have left enough, `NoSkyPixelsError` is raised. Use a wider cutout, raise `eps_sky`, or pass `sky_level=` (and `sky_level_err=`) to subtract a sky level you supply.

If the halo fit failed, or the fixed radius itself leaves too few pixels, the sky is instead taken as a constant from the outermost quarter of the pixels (at least 10 where there are that many), with a `UserWarning`. With `allow_downgrade=False` it raises a `ValueError`.

A supplied `sky_level` is subtracted unchanged at every cadence. No fit, temporal smoothing or stray-light detection is done, so no cadences are flagged.

### Robust fit and uncertainties

The fit is a robust Huber–Tukey iteratively reweighted least squares, run in 64-bit JAX in cadence chunks to bound memory:

1. It is seeded from the spatial median, which keeps clusters of outliers in the corners from steering it. The seed is itself a Huber-weighted solve.
2. Seven further Huber steps follow (8 Huber solves in all, $c_H = 1.345$).
3. Two curvature-guarded Tukey biweight steps finish ($c_B = 4.685$).

The coefficient covariance is the $P \times P$ HC2 Huber–Street–Carroll–Ruppert sandwich estimator, with $(1 - h_{ii})^{-1}$ leverage scaling.

## Smoothing in time

The per-cadence robust fit stays the measurement. A Matern-3/2 state-space model (Kalman filter and RTS smoother) then smooths each coefficient over cadences. This removes the high-frequency noise of the per-cadence fit while following real ramps.

- The amplitude and timescale of each coefficient are set by maximum likelihood.
- The measurement covariance comes from the per-cadence `BKG_CHOL`.
- Gaps are handled by the time steps.
- Cadences more than $5\sigma$ from the prediction are gated and re-interpolated.
- Cadences with the `QUALITY` stray-light bits (2048, 4096) are left out of the fit and keep their per-cadence estimate.

`FLUX_BKG`, `FLUX_BKG_ERR` and `BKG_CHOL` come from the smoothed state. It already contains the column-smear noise, so `tessbkgd` does not add it twice.

The smoothing is skipped for fewer than 50 usable cadences, or when no `TIME` is available (pass `time=` to `estimate_background` for raw arrays). `TBTPNOTE` says why. `temporal_prior=False` gives the independent per-cadence output. The search for scattered light is part of the smoothing, so no cadences are flagged then.

## Scattered light

Scattered light that carries no `QUALITY` bit is found from the data by `tessbkgd.temporal.find_straylight_episodes`. It looks for clusters of large cadence-to-cadence steps, or a sky level far above its running lower quartile, in robust sigmas of the quiet data. Each episode is padded by half an hour.

These episodes are treated like flagged ones: they are kept out of the temporal fit and keep their own estimate. They are also flagged in the output by setting `QUALITY` bit 4096, so that later code can drop them. `TBTPDET` counts them.

### Where the flags go

`flag_target` chooses:

| Value | Effect |
|---|---|
| `"quality"` (default) | sets bit 4096 in `QUALITY`. Use this for `halophot`. |
| `"halo_quality"` | writes `HALO_STRAYLIGHT_BIT` (65536) to a separate `HALO_QUALITY` column and leaves `QUALITY` alone. `halophot` does not read that column, so the cadences are kept unless you mask them, and a `UserWarning` says so. |
| `"none"` | writes no flag. |

### The cap

At most `max_flagged_fraction` (default 0.5) of the usable cadences are flagged. Beyond that, a `UserWarning` is raised, only the highest-excess cadences are flagged, and `TBTPBAIL = True`. Every detected glare cadence, flagged or not, stays out of the temporal fit and keeps its own estimate. `TBTPRAW` is the number detected, `TBTPMAX` the cap and `TBTPOVER` the part over the cap.

### What the detector cannot do

It assumes a mostly quiet sector. Its robust scatter and its 3-day running lower quartile degrade as the glare fraction grows. When more than half of a sector is glare, or a single episode lasts longer than about 2 days, it can fail to see the glare at all, with no warning and `TBTPBAIL = False`. For such sectors, compare `TBTPRAW` with what you expect and look at the background light curve.

## Diagnostics

`plot_diagnostics(tpf, result)`, or `diag.plot(tpf)`, draws a four-panel figure: the median image and sky mask, the background model, the residuals as z-scores, and the background against the target flux.

`estimate_background` returns the background without changing the file. It also takes a raw array:

```python
import lightkurve as lk
import tessbkgd

tpf = lk.read("tess...-s_tp.fits")
est = tessbkgd.estimate_background(tpf)  # est.bkg, est.bkg_err, est.mask

flux_cube_3d = tpf.hdu[1].data["FLUX"]  # shape (n_cad, ny, nx)
est_raw = tessbkgd.estimate_background(flux_cube_3d, order=(2, 1))
```

A raw array carries no times, so without `time=` it is not smoothed.

## Command line

```bash
tessbkgd input_tpf.fits -o clean_tpf.fits --order 2,1 --exclusion-radius 15 --plot diag.png --overwrite
```

Other options:

- sky selection: `--eps-sky`, `--no-halo-aware`, `--no-downgrade`;
- sky level: `--sky-level`, `--sky-level-err`;
- smoothing: `--no-temporal-prior`;
- stray light: `--flag-target {quality,halo_quality,none}` and `--max-flagged-fraction F`;
- progress: `-v`.

## Public names

`tessbkgd.__all__` has 11 names:

- `subtract_background`, `estimate_background`, `plot_diagnostics`
- `BackgroundConfig`, `BackgroundEstimate`, `BackgroundDiagnostics`, `PixelQuality`
- `HALO_STRAYLIGHT_BIT` (65536, `HALO_QUALITY`), `DETECTED_STRAYLIGHT_BIT` (4096, `QUALITY`)
- `bkgd_tpf` (deprecated), `__version__`

The low-level helpers for the `HALOCVER = 1` FITS contract (`BkgCovariance`, `read_bkgsub_state`, `read_smear_err`, `read_bkg_covariance`, `write_tessbkgd_provenance`, `pack_bkg_chol`, `unpack_bkg_chol`, `resolve_cache_dir`) are in `tessbkgd._contract`. The local 64-bit JAX helpers (`in_float64`, `run_in`, `cast_tree`) are in `tessbkgd._precision`.

## Deprecated `bkgd_tpf`

`tessbkgd.bkgd_tpf` remains as a compatibility subclass. It uses the current solver and raises a `DeprecationWarning`.

```python
tpf.__class__ = tessbkgd.bkgd_tpf
bkgd, bkgd_mask = tpf.subtract_bkgd(order="linear")
```

## JAX on Python 3.11

JAX 0.10, the newest that installs on Python 3.11, can hang on machines with 2 or 3 threads. On JAX older than 0.11, importing `tessbkgd` adds `--xla_cpu_enable_concurrency_optimized_scheduler=false` to `XLA_FLAGS`, unless you have already set that flag. JAX reads it when it starts its CPU backend. If you run JAX before importing `tessbkgd`, set the flag in your environment.
