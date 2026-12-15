# One detector pixel, two sky positions

An audit of automated fits 37611 and 37617 in the DAWN JWST Archive (DJA) **gds-grizli-v7.2** catalog. These are catalog rows, not vetted record-breaking galaxies. Neither the bad pixel nor the galaxy JADES 320129 is a new discovery. The question is whether the F277W excess at one position is enough to explain the other position's extreme redshift fit.

**Result:** A pointing change put these positions on the same pixel, 1,095 seconds apart. F277W flux drops by 28.51 and 28.28 nJy on remeasurement. Subtracting the **first** difference from 37617 alone in F277W shifts its fit from z = 17.16 to 5.79; the preference changes sign at 16.58 nJy. In two separate JADES visit groups 37617 is bright even at 1.15 µm, inconsistent with all that light coming from a single galaxy at z = 17. The nine-filter fits give 5.94 in both groups. These data do not establish a unique redshift: Hα near z = 4 is an alternative to [O III] near z = 6 in F335M. No secure redshift for 37611 follows from this test.

## Reproduce from public files

Use Python 3.14, an internet connection and an empty directory for the cache. No account, private files or project-specific installation is needed. From this checkout:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python audit.py
```

The first run streams roughly 2 GB. It checks published byte ranges against SHA-256 digests recorded during this analysis, retains reduced data under `.cache/` (or `$JWST_CACHE`), and writes `output/`. Run the same command again to use the cache. Do not run with Python assertions disabled. To reproduce from scratch after changing inputs, use a new empty cache. Archive changes or a changed UCSC certificate can invalidate this snapshot: do not bypass verification. The JADES mirror presented an expired leaf; `visits.py` checks the exact certificate fingerprint before any request and verifies the slices separately. This establishes continuity, not independent CA authentication. The hashes are investigator receipts, not publisher signatures.

| Output | What to inspect |
| --- | --- |
| `audit.json` | Positions, mask values, matched losses, fit sensitivity, visit fits, JADES DR5 catalog comparison |
| `raw.csv` | First/last differential ramp rates in DN/s at the detector address and the nearest pixel to each sky position. Coordinates are one-based. |
| `photometry.csv` | Released 0.50 arcsec diameter fluxes and remeasured fluxes, uncertainties and coverage. Blank is not zero. |
| `baseline.csv` | Reconstructed vs released fit for each input row. Grid minima must agree. |
| `sweep.csv` | Change in profile fit as a function of the amount removed from F277W alone |
| `pairs.csv`, `comparison.csv` | Same-address pairs and repeat detection bins for the fixed cohort |
| `visits.csv` | The two nine-filter fits' input aperture fluxes and local scatter in nJy |
| `pair.webp`, `cutout.webp` | Sky images, north up and east left. Cutout is centered on 37617. |

## What is and is not tested

* `sample.csv` is a frozen case-control input, **not an all-sky search**. It lists 312 positions in programs 2514 and 6541 and 303 distinct comparison positions with nearby F277W brightness. The original screen looked for a 0063 GOOD to 0076 DO_NOT_USE change, a two-filter sky coincidence at one address (32 mas radius), and a sustained central ramp contrast. Membership and comparison assignment are inputs, not independently rediscovered here. This repository reproduces the measurements and tests conditional on this list, including raw first/middle/final group contrasts for the featured address, not the original field sweep. The 158-row subset uses released z_phot > 14 and z_phot_chi2 >= 0. It is not a prevalence estimate. The controls need not match colors, galaxy profiles, neighbors or depth.
* `archive.py` obtains DAWN WCS tables, catalog, F277W image, EAZY archive, CRDS masks, historical Grizli mask and public MAST images. For first-integration raw ramps at (1669,809) we difference reads, divide by elapsed group time and subtract the median perimeter of the surrounding 5 by 5 square. The subsequent November dark is not simultaneous. A sky position moving off the bad address should lose the sharp excess even as the detector retains it.
* `measure.py` uses fixed sky coordinates and the DAWN aligned per-exposure WCS. It rejects nonfinite and DO_NOT_USE samples, projects clean native pixels to a 15 mas grid with the local WCS derivative, and combines surviving data by exposure time. Background: 7–13 native pixels, then a 0.37–0.58 arcsec annulus. Require full coverage inside 0.06 arcsec, at least 98% in the aperture, over 90% in the annulus and 12 or more usable offsets. Uncertainty is 1.4826 times the median absolute deviation of local offset apertures. Overlap and neighbors matter; these are not calibrated tail probabilities. No deblending, recentering or imputation of missing cores.
* The F277W paired test compares two different exposures of GO 2514 at the same detector address. The crossed reference pairs the lower-ID losses with the higher-ID losses at every other address. This and the featured example were selected after examining the data. Both measurements share calibration; no blind prediction or independent error on the loss difference is claimed.
* `fit.py` uses the archived 294 redshifts, 15 template responses, fluxes, valid filters, zeropoints and errors. Nonnegative least squares includes the 5% positive-flux term. The released first-bin sentinel is −1. Positive delta means the best grid chi-square above 14 exceeds the best at or below 14. The one-band intervention converts 0.50 arcsec aperture changes to EAZY inputs using that row's original total/aperture ratio, keeps statistical errors and the other 16 bands fixed, and recomputes the fractional error term. The three-band fit replaces fluxes and local errors. Raw and dark rate estimates are nominal conversions assuming two equally weighted exposures, not historical drizzle weights.
* The repeat detection rule is one clean band at least five times local scatter or two at least three times. No repeat detection requires all three below three and no other original band reaching five. Missing, marginal and other-band detections remain separate. Do not treat a lack of redetection as an empty sky or turn a fit to noise into a distance.
* `visits.py` uses two separate PID 1180 visit groups at fixed positions, 0.25 arcsec diameter, 36 offset apertures and different data from the implicated GO 2514 images. Long-wave files are module B; short-wave headers say MULTIPLE. Each fit uses its own nine bands, no DAWN zeropoint offsets and no cross-filter PSF correction. The catalog comparison may share those observations. Photometric fits are not spectra. No exact distance, unique emission-line ID or absence of blending follows.

**Important alternative:** The [Grizli mask at the revision named by the mosaic](https://github.com/gbrammer/grizli/tree/1f14ac1a9c1702400f42ea5555c7dad277d31437/grizli/data) already contains this address. A source-tree mask is not a log of runtime pixel weights. The current calibrated data already apply mask 0076. The remeasurement uses affected visits only, not all inputs to DAWN. Changes in processing, sky subtraction, coverage, blends and weighting could also affect the measured differences. This is an association and sensitivity test, not proof of the execution of a specific pipeline bug or an exact reconstruction of historical weights.

## Credits and prior work

Analysis: Luke Heitman (@lheitman0), with AI assistance for research, code, alternative checks and writing. Not reviewed by the instrument or survey teams. Based on public NASA/ESA/CSA JWST observations obtained from [MAST](https://archive.stsci.edu/), operated by STScI. PANORAMIC [GO 2514](https://www.stsci.edu/jwst-program-info/program?program=2514) (PI Christina C. Williams); [DD 6541](https://www.stsci.edu/jwst-program-info/program?program=6541) (PI Eiichi Egami); [calibration 4442](https://www.stsci.edu/jwst-program-info/program?program=4442) (PI Alicia Canipe); JADES [GTO 1180](https://www.stsci.edu/jwst-program-info/program?program=1180) (PI Daniel Eisenstein). [JADES DR5](https://doi.org/10.17909/8tdj-8n28), [imaging](https://arxiv.org/abs/2601.15954) and [photometry](https://arxiv.org/abs/2601.15956). Images are cropped, stretched and annotated as indicated.

Some of the data products presented herein were retrieved from the Dawn JWST Archive (DJA). DJA is an initiative of the Cosmic Dawn Center (DAWN), which is funded by the Danish National Research Foundation under grant DNRF140. [DJA v7](https://dawn-cph.github.io/dja/imaging/v7/), [Grizli](https://doi.org/10.5281/zenodo.1146904), [Valentino et al. 2023](https://ui.adsabs.harvard.edu/abs/2023ApJ...947...20V/abstract), [EAZY](https://github.com/gbrammer/eazy-py).

Prior art includes [Austin et al., EPOCHS-DR2 I](https://arxiv.org/html/2609.24987v1#S3.SS1.p4) on dithered NIRCam pixels mimicking high-redshift dropouts, [Grizli issue 200](https://github.com/gbrammer/grizli/issues/200), [issue 233](https://github.com/gbrammer/grizli/issues/233) and the analogous [Roman detector-twin audit by Ashar Ahmed Fazal](https://skydex.org/roman-wfi-hot-pixel-false-transients). No claim of priority for the technique, the address, the galaxy or the existence of contamination.
