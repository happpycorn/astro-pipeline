# The Python environment

[Setup](../README.md#run-locally) · [Experience](README.md) · [Open items](open-items.md)

Since 2026-12-26 one environment, `astro_env`, runs every telescope, target and STPSF. It replaced `jwst_env`, `hst_env` and `stpsf_env`. [requirements.in](../requirements.in) lists the direct dependencies and [requirements.txt](../requirements.txt) pins all 142 packages.

## Versions that cannot move freely

| Package | Limit | Reason |
|---|---|---|
| numpy | below 2.4 | STPSF 2.2.0 |
| gwcs | below 0.27, not pinned in the input file | JWST 1.20.2 |
| tweakwcs | 0.8.12 | The newest one that fits is 0.9.4. The old version keeps TweakReg and the Hubble steps as they were |

Against `jwst_env` only NumPy changed, from 2.4.4 to 2.3.5. Hubble moved to older SciPy, gwcs and asdf, and STPSF to Astropy 7.2.0, photutils 2.3.0 and poppy 1.2.1.

## What was compared

| Check | Result |
|---|---|
| All tests, on 2026-12-26 | 171 and 27 pass |
| N159 `picture --verify`, whole frame | Identical to version 55 |
| L483 `nebula`, `star_layer`, `picture` | Nebula layers identical to version 11. The 16-bit picture differs by one count in 33 pixels, the same with `jwst_env` |
| IC 2163 `picture` | One count of 65535 in 1438 values of the PNG. The JPEGs differ by at most 3 of 255 in up to 204 values. `jwst_env` gives an identical PNG |
| Hubble `matched F439W` | At most 6 × 10⁻⁵ in one pixel, 8 × 10⁻⁸ RMS, for a median of 0.9. `hst_env` gives an identical file |
| Hubble `groups`, `positions`, `project` for F435W_10272 and F439W_6483_01 | Identical, cosmic-ray flags included |
| STPSF `stamp` and `pupils` of F335M | Identical to `stpsf_env` |
| Stage 3 with TweakReg, NGC 5134 F300M, 16 slices | Identical to `jwst_env`, sky positions included |
| Stages 1 and 2, one NIRCam F300M and one MIRI F770W exposure of NGC 5134 | Identical to `jwst_env` |

Not repeated: the L483 star fit and StarNet steps, the MIRI steps of IC 2163, GraXpert, PCA and NMF.

The differences come from rounding in NumPy and SciPy and are far below the noise. IC 2163 and Hubble mosaics made from now on will therefore not match the saved files bit by bit. The three old folders were deleted on 2026-12-26. Their requirement files are in git, for example `git show 3845e2a:requirements-hst.txt`.

## After changing a version

Build the new set in a separate folder and repeat the table above. Keep the old one until then. If a result differs, run the same step with the old environment first. That tells a changed package from a step that was never exact. Write the output to `~/scratch`, because `/tmp` is a memory disk of 5.9 GB here.
