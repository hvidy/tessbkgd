# AGENTS.md

`tessbkgd` subtracts the sky from a *TESS* target pixel file of a bright star. It is step two of `mundey` (calibrate) -> **`tessbkgd`** (sky) -> `halophot` (light curve) -> `sippy` (power spectrum).

## Using it on a star

Install from GitHub, not PyPI (the PyPI `tessbkgd` is old). Python 3.11 or later:

```bash
pip install "tessbkgd @ git+https://github.com/hvidy/tessbkgd.git@v2.1.0"
```

```python
import lightkurve as lk
import tessbkgd

tpf = lk.read("calibrated_tp.fits")
clean, sky = tessbkgd.subtract_background(tpf, return_diagnostics=True)
sky.plot(tpf, save_path="sky.png")  # open this and describe it to the user
clean.to_fits("clean_tp.fits", overwrite=True)
```

- Use it after `mundey`, when the star's halo reaches the pixels normally used for sky. If it does not, the sky-subtracted files on MAST are enough.
- Start with the defaults: the sky pixels are chosen from a fit to the halo.
- If the figure shows cyan outlines inside the halo or on spilled columns, then raise `exclusion_radius`. Otherwise leave it.
- If you get `NoSkyPixelsError`, no sky is left in the stamp. Use a wider cutout, or ask the user for a sky level (`sky_level=`). Do not guess one.
- If you get "Halo-aware sky selection failed", only a fixed circle round the star and the spilled columns was left out. A stamp that reaches less than 30 pixels from the star always does this. Tell the user.
- Run each step of the chain in its own Python process, because memory is not given back. Save with `.to_fits(...)` and read it back with `lightkurve.read`.
- Warnings are explained in [docs/troubleshooting.md](docs/troubleshooting.md).

### Do not

- Do not subtract the sky a second time by another method, before or after.
- Do not change `flag_target`. `halophot` does not read `"halo_quality"`, so it would keep the bad exposures.
- Do not silence warnings. Report them to the user in plain words.
- If you try an option that changes the result, report every version you tried, not only the best one. Never tune options until a peak appears in the power spectrum.

### Check before you trust the result

A run without an error is not a success. Look at `sky.png`:

- the cyan pixels are clear of the star, its halo and its spilled charge;
- the fitted sky is gentle, with no peak at the star;
- the sky pixels in the residuals have no large areas of one strong colour;
- the sky level and the star's flux do not move together.

Also say how many exposures were marked for scattered light (`sky.temporal.detected.sum()`, when `sky.temporal` is not `None`). The marking assumes a mostly quiet sector.

## Changing the code

```bash
uv sync --extra dev
uv run ruff check src tests   # about a second
uv run pytest                 # about 90 s
```

The method is described in [docs/technical-notes.md](docs/technical-notes.md). Tests and the sibling packages rely on these rules:

- `src/tessbkgd/_contract.py` (the FITS header and column format) is shared with `mundey` and `halophot`. A test pins its checksum and line count: change it only together with them.
- Importing the package must not turn on 64-bit JAX. Use the helpers in `_precision.py`.
- The public names in `__all__` are pinned by a test.
- Do not loosen a test's tolerance to make it pass.
- A pure clean-up must not change the numbers.
- The repository is public. Do not commit data files, calibration files, or unpublished light curves and results.

Pull requests go to `dev`.
