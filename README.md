# tessbkgd

[![Licence](http://img.shields.io/badge/license-GPLv3-blue.svg?style=flat)](http://www.gnu.org/licenses/gpl-3.0.html)

`tessbkgd` measures the sky behind a bright star in a *TESS* target pixel file and subtracts it. It looks for sky away from the star's **halo**, the wide, faint light that spreads around a bright star, and it follows the sky as it changes with time.

![Four panels from a made-up bright star: the pixels used as sky form a ring well away from the star, the fitted sky is a smooth surface, the leftover in those pixels is close to zero, and the star's light stays flat while the sky level rises.](images/sky.png)

*The figure to check after every run, here for the made-up star in the [tutorial](notebooks/tutorial.ipynb). The orange line is noisier at the end, where the sky changes fast, but by only a few hundred electrons per second out of 2.2 million.*

## Do you need it?

It is step two of four:

1. [`mundey`](https://github.com/hvidy/mundey) calibrates the pixels.
2. **`tessbkgd` subtracts the sky.**
3. [`halophot`](https://github.com/hvidy/halophot) makes the light curve.
4. [`sippy`](https://github.com/benjaminpope/sippy) (installed as `sippy-astro`) makes the power spectrum.

Use it when the star is so bright that its halo reaches the pixels normally used to measure the sky. **You do not need it for most stars:** the target pixel files on MAST already have the sky subtracted. halophot's page [A very bright TESS star](https://github.com/hvidy/halophot/blob/stable/docs/bright-tess-star.md) goes through all four steps.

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

tpf = lk.read("calibrated_tp.fits")  # your file, from mundey or from MAST
clean, sky = tessbkgd.subtract_background(tpf, return_diagnostics=True)
sky.plot(tpf, save_path="sky.png")  # look at this before going on
clean.to_fits("clean_tp.fits", overwrite=True)  # input for halophot
```

`clean` is a copy of your file with the sky removed. Some scattered light is always present, and goes out with the sky. Exposures where it changes too fast or rises too high to remove cleanly are marked as bad (`QUALITY` bit 4096), and `halophot` leaves them out.

## Tutorial

**[Five steps with a made-up star](notebooks/tutorial.ipynb)**: nothing to download, about a minute to run, and you can compare the result with the right answer.

## Is the result good?

Open `sky.png` and check all four panels.

| Panel | Good | Bad |
|---|---|---|
| Top left: the image | Cyan lines surround sky pixels that are clear of the star, its halo and its spilled charge | Cyan pixels on or next to bright light |
| Top right: the fitted sky | A gentle surface | A sharp peak on the star: halo got into the sky |
| Bottom left: what is left | The sky pixels mix red and blue, or are pale | Large areas of one strong colour among the sky pixels |
| Bottom right: sky (blue) and star (orange) over time | The two do not move together | The orange line follows the blue one |

Big rises of the blue line near the ends of an orbit are usually scattered light. The marking of bad exposures assumes that most of the sector is quiet.

If you got a warning or an error, see [Warnings, options and memory](docs/troubleshooting.md). Stamps that reach less than 30 pixels from the star, such as small TessCut cutouts, are too small for the halo fit and give a warning.

## More

- [Warnings, options and memory](docs/troubleshooting.md)
- [Technical notes](docs/technical-notes.md): the method, all options and the command line
- [Changelog](CHANGELOG.md)

Using an AI assistant? Point it to [AGENTS.md](AGENTS.md).
