# tessbkgd

[![Licence](http://img.shields.io/badge/license-GPLv3-blue.svg?style=flat)](http://www.gnu.org/licenses/gpl-3.0.html)

`tessbkgd` measures the sky behind a bright star in a *TESS* target pixel file and subtracts it. You need it when the star's halo spreads into the pixels normally used to measure the sky.

It is the second step of four:

1. [`mundey`](https://github.com/hvidy/mundey) calibrates the pixels.
2. `tessbkgd` subtracts the sky.
3. [`halophot`](https://github.com/hvidy/halophot) makes the light curve.
4. [`sippy`](https://github.com/benjaminpope/sippy) (installed as `sippy-astro`) makes the power spectrum.

halophot's page [A very bright TESS star](https://github.com/hvidy/halophot/blob/stable/docs/bright-tess-star.md) goes through the chain.

## Install

You need Python 3.11 or later.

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

clean, sky = tessbkgd.subtract_background(calibrated, return_diagnostics=True)

sky.plot(calibrated, save_path="sky.png")  # check by eye
if sky.temporal is not None:
    print(sky.temporal.detected.sum(), "cadences flagged for scattered light")
clean.to_fits("iot_dra_clean_tp.fits", overwrite=True)  # input for halophot
```

`clean` is a copy with the sky removed. `calibrated` is not changed.

## Check the figure

- **Top left:** cyan lines surround the sky pixels. They should be clear of the star, its halo and its spilled charge.
- **Top right:** the fitted sky. It should be smooth, with no bright patch at the star.
- **Bottom left:** what is left after subtraction. The sky pixels should show no pattern that grows towards the star.
- **Bottom right:** the sky level (blue) and the star's flux (orange). They should not move together.

Some scattered light is always present, and is subtracted with the sky. Only cadences where it rises too fast or too high to subtract cleanly are flagged (`QUALITY` bit 4096), and `halophot` leaves them out. The detector assumes a mostly quiet sector, so check the blue line if yours is not.

## Warnings and errors

- **"Halo-aware sky selection failed ... using the fixed exclusion_radius=15 px"**: it could not model how the halo fades, so it only excludes 15 pixels around the star (and any columns flagged for spilled charge). Halo left in the sky removes some of the star's signal. Check the cyan pixels and the bottom right panel.
- **"Fitted background correlates strongly with target aperture flux"**: the sky level and the star's flux change together, perhaps because the sky pixels contain starlight. Check the bottom right panel. Try a larger `exclusion_radius=` and compare.
- **"order capped" or "order downgraded"**: the sky pixels only support a simpler sky model. This is common for very bright stars and needs no action.
- **"falling back to ... outer-edge pixels"**: almost no sky pixels are left. Do not trust the result without checking it.
- **`NoSkyPixelsError`**: the halo fills the stamp, so no sky is left. Use a bigger cutout or pass `sky_level=`. Files from MAST have a fixed size.

## Options

- `sky_level=100`: subtract a value you supply (e⁻/s per pixel) instead of fitting. It is the same at every cadence.
- `eps_sky=0.2`: allow sky pixels with more halo (the default 0.1 means a tenth of the sky). Use it if no pixels are left.
- `temporal_prior=False`: do not smooth the sky in time.

With `sky_level=` or `temporal_prior=False`, no cadences are flagged.

## Time and memory

The example takes a few minutes and about 4 GB of memory on a laptop (one sector of 2-minute data, 135 × 25 pixels). Larger stamps and 20-second data need much more.

## More

[Technical notes](docs/technical-notes.md) cover the method, all options and the command line. See also the [changelog](CHANGELOG.md).
