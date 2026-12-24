# Changelog

The main changes in each version. The commit history has the details.

## [2.1.1] - 2026-12-24

You can now install it with `pip install tessbkgd`. The code has not changed, so your results will be the same as with 2.1.0.

## [2.1.0] - 2026-12-22

This version measures the sky better around very bright stars. New since 2.0.1:

- **The sky is measured away from the star's halo.** `tessbkgd` fits how the halo fades with distance from the star, and uses only pixels where the halo is fainter than a tenth of the sky. Before, some of the halo could be taken for sky, and part of the star's signal was subtracted with it.
- **The sky is smoothed in time,** so less of its noise gets into the light curve.
- **Strong scattered light is flagged,** so that `halophot` leaves those cadences out. There is always some scattered light, and it is subtracted as part of the sky. A cadence is flagged only where the sky changes very fast or rises far above its usual level.

If the halo fills the whole stamp, `tessbkgd` now stops and says so. Give it a sky level that you know, with `sky_level=`.

## [2.0.1] - 2026-11-20

- Better error bars, and catalogue stars are masked at their position on the date of the observation.

## [2.0.0] - 2026-11-14

- `tessbkgd` was rewritten. One function, `subtract_background`, takes a `lightkurve` target pixel file and returns one without the sky.
