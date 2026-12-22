# tessbkgd

[![Licence](http://img.shields.io/badge/license-GPLv3-blue.svg?style=flat)](http://www.gnu.org/licenses/gpl-3.0.html)

`tessbkgd` measures the sky behind a bright star in a *TESS* target pixel file and subtracts it. You need it when the star's halo spreads into the pixels normally used to measure the sky.

It is step two of four:

1. [`mundey`](https://github.com/hvidy/mundey) calibrates the pixels.
2. `tessbkgd` subtracts the sky.
3. [`halophot`](https://github.com/hvidy/halophot) makes the light curve.
4. [`sippy`](https://github.com/benjaminpope/sippy) (installed as `sippy-astro`) makes the power spectrum.

halophot's page [A very bright TESS star](https://github.com/hvidy/halophot/blob/stable/docs/bright-tess-star.md) goes through the chain.

## Install

Python 3.11 or later:

```bash
pip install "tessbkgd @ git+https://github.com/hvidy/tessbkgd.git@v2.1.0"
```

Do not use `pip install tessbkgd`: PyPI has an old, different version.

## Example

```python
import lightkurve as lk
import tessbkgd

# iota Draconis, a bright red giant. In the full chain, `calibrated` is the file
# from mundey. A standard file from MAST also works, so this runs as it is.
calibrated = lk.search_targetpixelfile(
    "iot Dra", author="SPOC", exptime=120, sector=15
).download()

# `clean` is a copy with the sky removed
clean, sky = tessbkgd.subtract_background(calibrated, return_diagnostics=True)

sky.plot(calibrated, save_path="sky.png")  # check by eye
if sky.temporal is not None:
    print(sky.temporal.detected.sum(), "cadences flagged for scattered light")
clean.to_fits("iot_dra_clean_tp.fits", overwrite=True)  # input for halophot
```

## Check the figure

- **Top left:** cyan lines surround the sky pixels. They should be clear of the star, its halo and its spilled charge.
- **Top right:** the fitted sky, a gentle surface. A sharp peak on the star means halo got into the sky.
- **Bottom left:** what is left after subtraction. The sky pixels should mix red and blue, without large areas of one colour.
- **Bottom right:** the sky level (blue) and the star's flux (orange). They should not move together. Big rises of the blue line near the ends of an orbit are usually scattered light.

Some scattered light is always present, and is subtracted with the sky. Only cadences where it rises too fast or too high to subtract cleanly are flagged (`QUALITY` bit 4096), and `halophot` leaves them out. The flagging assumes a mostly quiet sector.

## Warnings and errors

- **"Halo-aware sky selection failed (...); using the fixed exclusion_radius=15 px"**: the run carries on, but the halo could not be modelled, so only 15 pixels around the star (and any columns flagged for spilled charge) are left out. "Halo exponent hit the search limit (0.80)" means the best fit was at the slowest fall-off tried. Halo further out may count as sky, which removes some of the star's signal. Check that the cyan pixels lie in dark parts of the stamp and that the blue line does not follow the orange one.
- **"Fitted background correlates strongly with target aperture flux"**: the sky pixels may contain starlight. Try a larger `exclusion_radius=` and compare.
- **"order capped" or "order downgraded"**: the sky pixels only support a simpler sky model. This is common for very bright stars.
- **"falling back to ... outer-edge pixels"**: almost no sky is left. Check the result carefully.
- **`NoSkyPixelsError`**: the halo fills the stamp, so no sky is left. Use a bigger cutout or pass `sky_level=`. Files from MAST have a fixed size.

## Options

- `sky_level=100`: subtract one value you supply (e⁻/s per pixel) at every cadence, instead of fitting.
- `eps_sky=0.2`: allow sky pixels with more halo, if none are left (default 0.1, a tenth of the sky).
- `temporal_prior=False`: do not smooth the sky in time.

With `sky_level=` or `temporal_prior=False`, no cadences are flagged.

## Time and memory

Allow memory of about five times the size of the target pixel file. The example's file is 1.3 GB (one sector of 2-minute data, 135 × 25 pixels), and the run takes a few minutes. Running in the same Python session as the calibration needs more, so save the calibrated file and start a fresh session.

## More

[Technical notes](docs/technical-notes.md) cover the method, all options and the command line. See also the [changelog](CHANGELOG.md).
