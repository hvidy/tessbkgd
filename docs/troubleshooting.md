# Warnings, options and memory

Back to the [README](../README.md).

## Warnings and errors

A warning means that the run carried on, but you should check the figure.

- **"Halo-aware sky selection failed (...); using the fixed exclusion_radius=15 px"**: the halo could not be modelled, so only 15 pixels around the star (and any columns flagged for spilled charge) are left out. Halo further out may count as sky, which removes some of the star's light. Check that the cyan pixels lie in dark parts of the image and that the orange line does not follow the blue one. The message in brackets says why:
  - "pixels span too small a range of radius": the stamp is too small. The fit needs pixels out to at least 30 pixels from the star.
  - "halo exponent hit the search limit (0.80)": the best fit was at the slowest fall-off that is tried.
- **"Fitted background correlates strongly with target aperture flux"**: the sky pixels may contain starlight. Try a larger `exclusion_radius=` and compare.
- **"order capped" or "order downgraded"**: the sky pixels only support a simpler sky surface. This is common for very bright stars.
- **"falling back to ... outer-edge pixels"**: almost no sky is left. Check the result carefully.
- **"Stray-light episode detector flagged ..."**: more than half of the exposures look affected by scattered light, so only the worst are marked. Look at the sky level over the whole sector before you use the light curve.
- **`NoSkyPixelsError`**: the halo fills the stamp, so no sky is left. Use a bigger cutout or pass `sky_level=`. Files from MAST have a fixed size.

## Options

Start with none of these.

- `sky_level=100`: subtract one value that you supply (electrons per second per pixel) from every exposure, instead of fitting.
- `eps_sky=0.2`: allow sky pixels with more halo in them, if none are left (the default, 0.1, is a tenth of the sky).
- `temporal_prior=False`: do not smooth the sky in time.

With `sky_level=` or `temporal_prior=False`, no exposures are marked for scattered light.

## Time and memory

Allow memory of about five times the size of the target pixel file. One sector of 2-minute data with 135 x 25 pixels is a 1.3 GB file, and takes a few minutes. Running in the same Python session as the calibration needs more, so save the calibrated file and start a fresh session.
