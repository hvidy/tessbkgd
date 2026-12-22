# Changelog

All notable changes to `tessbkgd` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.1.0] - 2026-12-22

### Added
- **Halo-aware sky selection (`halo.py`, `masking.py`)**: Around a saturated star the median image is fitted with `A r^-alpha + B` and a pixel is sky only where `A r^-alpha < eps_sky * B` (`eps_sky=0.1`); `exclusion_radius` becomes the minimum radius. Fit parameters, sky radius and sky-pixel range are written to the PIXELS header (`TBHALO`, `TBHALOFB`, `TBHALOA`, `TBHALOAL`, `TBHALOB`, `TBSKYRAD`, `TBEPSSKY`, `TBSKYN`, `TBSKYR0`, `TBSKYR1`). A failed fit falls back to the fixed radius with a `UserWarning` and `TBHALOFB = True`. `halo_aware=False` restores the previous mask.
- **Order cap without extrapolation (`masking.cap_order_to_target_support`)**: with a saturated star the polynomial order is limited to what the sky pixels constrain at the star (constant when the star lies outside the sky pixels' bounding box, otherwise at most the number of distinct sky rows/columns on the thinner side). Recorded in `TBORDCAP`.
- **`NoSkyPixelsError` and `sky_level=`**: when the halo-aware radius leaves no sky pixel the fit raises instead of falling back silently; `sky_level` / `sky_level_err` supply the sky directly (`TBSKYLEV`).
- **Temporal prior (`temporal.py`)**: Matern-3/2 state-space smoother (Kalman filter + RTS) over the per-cadence background coefficients, default on (`temporal_prior=False` for the previous output). Innovation gating at 5 sigma; stray-light-flagged cadences (`QUALITY` 2048/4096) keep their per-cadence fit. `BKG_CHOL` and `FLUX_BKG_ERR` come from the smoothed state and already include column-smear noise. Hyperparameters in the header (`TBTPRIOR`, `TBTPN`, `TBTPGATE`, `TBTPFLAG`, `TBAMPnn`, `TBELLnn`, `TBTPNOTE`).
- **Stray-light episodes found in the data (`temporal.find_straylight_episodes`)**: cadences inside scattered-light episodes (clusters of steps more than 8 robust sigma, or a sky level more than 8 robust sigma above its 3-day running lower quartile) are excluded from the hyperparameter fit, keep their per-cadence estimate, are returned as `TemporalPriorResult.detected`, and get `QUALITY` bit 4096 in the output TPF (`TBTPDET`) unless `flag_target` says otherwise (below). The default output is unchanged by the options below.
- **Strap-column fallback (`masking.py`)**: when fewer than 50 (or 10 per coefficient) sky pixels remain outside the `STRAP_COL` pixels, those pixels are admitted as sky, with a `UserWarning`, `BackgroundDiagnostics.strap_fallback` and `TBSTRAP`; strap columns respond a few per cent differently from normal ones, so the background is then uncertain at that level.
- **`flag_target` (`BackgroundConfig`, `subtract_background`, `--flag-target`)**: where the data-detected stray-light flags are written: `"quality"` (default: `QUALITY |= 4096`, as before), `"halo_quality"` (leave SPOC `QUALITY` untouched and set `HALO_STRAYLIGHT_BIT = 1 << 16` in a separate 32-bit `HALO_QUALITY` column, created if missing; re-runs clear stale bits and keep the others) or `"none"` (header cards and diagnostics only). `"halo_quality"` emits a `UserWarning`: halophot does not read that column, so the flagged cadences are kept unless you mask them yourself; for halophot keep the default `"quality"`. `HALO_STRAYLIGHT_BIT` and `DETECTED_STRAYLIGHT_BIT` are exported from the package.
- **`max_flagged_fraction` (`BackgroundConfig`, `estimate_background`, `subtract_background`, `--max-flagged-fraction`)**: the most that the stray-light detector may flag, as a fraction of usable cadences (default 0.5, was a fixed 0.30). Above it only the highest-excess cadences are flagged, with a `UserWarning`. New header cards `TBTPBAIL` (the cap was hit), `TBTPRAW` (cadences detected before the cap), `TBTPMAX` (the cap) and `TBTPOVER` (detected but over the cap, so not flagged); `TBTPDET` stays the number of flags written. Stale temporal cards are removed when a TPF is processed again.
- **Raw-array inputs (`estimate_background`)**: new `time=` and `quality=` arguments give the temporal prior the cadence times and `QUALITY` flags that a TPF carries in its columns; without `time` the prior is skipped.
- **More diagnostics (`BackgroundDiagnostics`)**: new fields `halo`, `temporal`, `coeffs_raw` (the per-cadence fit before smoothing), `order_cap_note` and `sky_level`.
- CLI: `--eps-sky`, `--no-halo-aware`, `--no-temporal-prior`, `--sky-level`, `--sky-level-err`, `--flag-target`, `--max-flagged-fraction`.

### Fixed
- **Silent stray-light bailout (`temporal.find_straylight_episodes`)**: when more than 30% of a sector's usable cadences were glare the detector returned no flags at all, without a warning, so the glare went into the smoother as quiet sky and greatly inflated the Matern amplitude. The cap is now 50%, and over it the detector warns and keeps the highest-excess cadences instead of none.
- **Glare over the cap no longer leaks into the smoother (`temporal.smooth_coefficients`)**: cadences detected as glare but not flagged because of the cap were still used as quiet-sky measurements, so they inflated the Matern amplitude and were replaced by the smoothed background. Every detected glare cadence, flagged or not, is now kept out of the measurements and keeps its own per-cadence estimate.
- A flare that ends within the last few cadences of a TPF is no longer discarded by the one-way-ramp guard, and a flare on a slow secular rise is no longer mistaken for a ramp.
- **Python 3.11 hang on 2- and 3-core machines (`_precision.py`)**: JAX 0.10.x, the newest JAX that installs on Python 3.11 (JAX 0.11 needs 3.12), can deadlock in its XLA CPU runtime when the intra-op thread pool has 2 or 3 threads: the process waits forever in `jax.device_get` inside the solver. It hung the Python 3.11 CI job. On JAX older than 0.11, importing `tessbkgd` now adds `--xla_cpu_enable_concurrency_optimized_scheduler=false` to `XLA_FLAGS` (a flag you already set, either way, is never overridden). The flag is read when JAX starts its CPU backend, so it must be present before the first JAX computation in the process; if you start JAX yourself first, set it in the environment. JAX 0.11 and newer are unaffected and left alone.

### Known limitations
- The stray-light detector assumes a mostly quiet sector. Its robust scatter and its 3-day running lower quartile both degrade as the glare fraction grows, and when more than half of a sector is glare, or one episode lasts longer than about 2 days, the level test can stop seeing the glare altogether, *without* `TBTPBAIL` or a warning (those report only what the detector found, not what it missed). Check `TBTPRAW` and the background light curve for such sectors. A baseline and noise estimate that hold up to higher glare fractions are planned for a later release.

### Changed
- Default behaviour changes (both can be switched off): halo-aware selection and the temporal prior. A cutout so narrow that the halo covers every pixel now raises `NoSkyPixelsError` instead of using a halo-contaminated fit.

### Documentation
- Corrected the robust iteration counts: the solver does a median-seeded Huber solve plus 7 Huber steps (8 Huber solves) and 2 Tukey steps, as the README says; the "4 Huber + 1 Tukey" in the 2.0.0 entry below was out of date.

## [2.0.2] - 2026-12-17

2.0.2 was never tagged; its changes are first released in 2.1.0.

### Fixed
- **Canonical `HALOCVER = 1` contract sync (`_contract.py`)**: Synchronized `_contract.py` with the canonical cross-package contract (`mundey`, `tessbkgd`, `halophot`), adding `("SMEARMOD", str)` to `_LC_META` so `write_lightcurve_fits` preserves Mundey smear-correction provenance across light-curve FITS serialization.

## [2.0.1] - 2026-11-20

### Fixed
- **Single-pixel-per-column `SMEAR_ERR` fallback (`solver.py`, `[TBKG-01]`)**: In `_compute_smear_decomposed_chunk`, fall back to 2D polynomial fit residuals across active pixels (with finite degrees-of-freedom factor `n_act / max(n_act - p_dim, 1)`) whenever every active column has at most 1 inlier (`n_el == 0`) or vertical degrees of freedom vanish, eliminating `100% NaN` `BKG_CHOL` / `FLUX_BKG_ERR` when `FLUX_ERR` is absent and restoring continuous Street–Carroll–Ruppert `c_rob` rescaling when `FLUX_ERR` is present.
- **Catalogue proper-motion epoch propagation (`masking.py`, `tessbkgd.py`, `[TBKG-02]`)**: Propagate `pmra` (`pm_ra_cosdec`), `pmdec`, and `ref_epoch` (defaulting to `2016.0` for Gaia tables containing `source_id` / `phot_g_mean_mag`, else `2000.0`) to the TPF mid-sector observation epoch `obs_time` (inferred from `TIME` + `BJDREFI`/`BJDREFF`, `tpf.time`, or `MJD-OBS`/`DATE-OBS`, suppressing `ErfaWarning` when distance is absent) before WCS projection in `build_wcs_source_mask`.
- **Stale covariance invalidation & strict `HALOCVER` validation (`tessbkgd.py`, `_contract.py`, `[TBKG-03b]`)**: Strip stale `BKG_CHOL` and `BKG_BASIS` extensions (emitting a `UserWarning`) when legacy `bkgd_tpf.flux_bkg = ...` overwrites `FLUX_BKG` directly, and validate `HDU[0]` and `HDU[1]` `HALOCVER` cards individually so boolean cards (`True`) cannot bypass integer checks via `1 == True`.
- **Wide interior bleed-gap curvature guard (`masking.py`, `[TBKG-P1]`)**: Detect interior all-masked column or row gaps spanning `> 50%` of the stamp width or height in `apply_curvature_and_rank_guards` (and coarse surface initialization) and downgrade `order >= 2` to `linear` (`1`) when `allow_downgrade=True`, preventing quadratic arch extrapolation of flank stellar wings across saturated cores.

### Documentation
- **Cross-package `HALOCVER = 1` smear covariance semantics (`[XPKG-01]`)**: Documented explicitly in `solver.py` and `_contract.py` that `HALOCVER = 1` schema is unchanged — `BKG_CHOL` intentionally represents pixel-independent background fit covariance conditional on column smear, while `BKG_BASIS` together with `PIXEL_QUALITY & BKG_USED` carry the WLS design geometry for downstream oblique smear propagation in `halophot`.

## [2.0.0] - 2026-11-14

### Added
- **Functional `lightkurve` API (`subtract_background`, `estimate_background`)**: Pure functional entry points operating across all raw rows of `hdu[1]` without mutating caller `TargetPixelFile` instances, returning `BackgroundEstimate` and optional `BackgroundDiagnostics`.
- **2D QR-equilibrated Chebyshev Huber–Tukey IRLS solver (`solver.py`)**: Batched JAX solver executing 4 convex Huber steps (`c_H = 1.345`) plus 1 rank-guarded Tukey biweight step (`c_B = 4.685`) *(as first released; see 2.1.0 for the current counts)* with adaptive MAD standardization over 8,192-cadence chunks (`< 270 MB` RAM) on an orthonormalized Chebyshev basis (`equilibrate_chebyshev_basis`).
- **Analytical sandwich covariance & column-coherent `SMEAR_ERR` propagation**: Separates `P x P` coefficient covariance into pixel-independent sandwich Cholesky factors (`BKG_CHOL`, conditional on column smear with Street–Carroll–Ruppert scaling on within-column centred residuals for `halophot`) and positive semi-definite column-coherent `SMEAR_ERR` covariance (`Sigma_{beta,smear,t}`) propagated into standalone `FLUX_BKG_ERR`, while preserving idempotent `subtract_background` round-trips.
- **`HALOCVER = 1` cross-package FITS contract (`_contract.py`)**: Standardized `HALOCVER`, `PixelQuality` (`NONE`, `STRAP_COL`, `SAT_BLEED`, `SMEAR_UNRESOLVED`, `SOURCE_MASK`, `BKG_USED`), `BkgCovariance`, `read_bkgsub_state`, `read_smear_err`, `read_bkg_covariance`, `write_tessbkgd_provenance`, `pack_bkg_chol`, `unpack_bkg_chol`, and `resolve_cache_dir` (with `$TESSBKGD_CACHE_DIR` -> `$TESS_BRIGHT_CACHE_DIR` -> `$SCRATCH/.cache/tess_bright` -> `$XDG_CACHE_HOME/tess_bright` -> `~/.cache/tess_bright` precedence, `create` flag, and symlink-aware `/fred` inode protection).
- **Dark-cadence detrended sky masking & WCS Gaia source masks (`masking.py`)**: Gradient-tolerant dark-25% median background masking (`build_background_mask`), per-cadence detrended temporal MAD variable-star rejection, circular Moffat-wing catalogue exclusion (`build_wcs_source_mask`), and curvature/rank auto-downgrade down to `BKG_ORD = 0` (including tiny `2x2` cutouts).
- **Locally scoped 64-bit JAX precision helpers (`_precision.py`)**: `@in_float64`, `run_in`, and `cast_tree` executing numerical kernels in `float64` without setting global `jax_enable_x64` on import.

### Changed
- Modernized package layout to `src/tessbkgd` with `hatchling` (`python >= 3.11`, `astropy >= 6.0`, `lightkurve >= 2.4`, `jax >= 0.4.30`) and excluded notebooks and FITS artefacts from source distributions (`sdist`).

### Deprecated
- Legacy `bkgd_tpf` subclass (`get_bkgd`, `subtract_bkgd`): retained as a compatibility shim delegating onto the v2.0 solver and emitting `DeprecationWarning`.
