# C/2017 K2 over the summer Milky Way

[Projects](../README.md) · [Recipe](../../../targets/k2.py) · [Moving objects](../../Topics/moving.md) · [Joining surveys](../../Topics/surveys.md)

The path of comet C/2017 K2 (PANSTARRS) from 2018-03-21 to 2022-08-02, at its true position and true angular size. The loops are the parallax of the orbit of the Earth. **Version 22** is the adopted picture, finished on 2026-12-28.

| | |
|---|---|
| Frame | 4500 × 3375 at 72 arcsec per pixel, about 90° × 67.5°, stereographic, turned so that the Milky Way lies along the bottom |
| Full size | 12560 × 9420 at 25.8 arcsec per pixel |
| Comet | 596 images on 592 UTC dates |
| Sky | NSNS on 94.1 % of the frame, other surveys in the lower right corner |

## Run it again

The inputs are still in the trial folder `~/scratch/c2017k2`, so name it.

```bash
astro_env/bin/python -m targets k2 all --data ~/scratch/c2017k2
```

| Step | Makes | Time |
|---|---|---|
| `comet` | `comet-2018-2021.npy`, `comet-2022.npy` | 15 s |
| `layers` | `layers.npy`: continuum, H-alpha, [OIII], [SII], linear | 35 s |
| `picture` | `k2-sky.png` and `k2.png` | 20 s |

On 2026-12-30 all of these came out identical to version 22, value for value. `comet full` also repeated both comet layers of the full size. The full-size sky has no step here. Its program is `full/big.py` in the trial folder: the same rules in strips, with every length multiplied by 628/225.

The recipe starts from cleaned images of the comet and from survey mosaics. How they were made is below. Those programs are one-off trials in the same folder, under `tail/` and `final/`.

## Where the comet comes from

| Source | Images | Archive |
|---|---|---|
| ZTF, Palomar | 538 | IRSA |
| ATLAS: Mauna Loa 20, Haleakala 18, Rio Hurtado 5, Sutherland 3 | 46 | CATCH |
| Catalina Sky Survey | 4 | CATCH |
| LCO 0.4 m: McDonald 2, Teide 1, Haleakala 1 | 4 | LCO |
| HST WFC3 F350LP, programs 15973 and 16309 | 3 | MAST |
| CFHT MegaCam | 1 | CADC |

[images.csv](images.csv) lists every image with its time. `own_light` is `no` for 19 ZTF dates whose light comes from neighbouring nights only: 8 had an uneven sky, 6 had the head on a chip edge, 5 had other faults. [gaps.csv](gaps.csv) compares the gaps of ZTF alone with those of all sources.

- **Selection.** The comet lay inside 2639 ZTF exposures. The first round took the best one per night and filter: 898, of which 896 could be cleaned.
- **Gaps.** ZTF alone has 19 gaps longer than 10 days, 536.5 days together. With all sources 16 remain, 364.6 days. The longest, 2021-11-13 to 2022-02-12, is 91.5 days, near the Sun.
- **Ten days** is the difference of the Julian dates (UTC), and at most 10 joins. ZTF times are the middle of the best exposure, the others the mean of the exposures used.
- One Catalina night is labelled 2020-03-07 in the archive. Its header and the position of the comet both say 2020-03-06.

## Where the sky comes from

| Light | Inside NSNS | In the corner | r in the overlap |
|---|---|---|---|
| Continuum | NSNS `vc` | 0.212 × CTA-FRAM V structure + 0.383 × Gaia + 0.192 | 0.91 |
| H-alpha | NSNS | 0.962 × SHASSA + 0.250 | 0.98 |
| [OIII] | NSNS | 0.017 × H-alpha + 0.047 | 0.85 |
| [SII] | NSNS | 0.176 × H-alpha − 0.437 | 0.72 |

The stars of the whole frame are CTA-FRAM R, V and B. The broad light of the Milky Way and its colour are Gaia flux maps.

## What is not an observation

- [OIII] and [SII] in the corner, and H-beta everywhere, are estimated from H-alpha.
- Almost every night is an average with its neighbours. Say "observations from 592 nights", not "592 photographs".
- Between two nights up to 10 days apart the comet fades from one into the other. Its place is right, its look in between is interpolated. Longer gaps stay empty.
- The colour of the comet is assigned. The two parts, before and after 2021-11-25, have different brightness curves, so the picture cannot be used for photometry.

## Choices that made the picture

- **Composition.** The first frame held only the loops and looked like two tubes. Starting again from the whole sky showed that the comet turns back near the Milky Way in 2022. The Milky Way became the ground, and the first loop sits on a third.
- **True size.** Enlarged ribbons, separate beads and a dashed line through the gaps were drawn and dropped.
- **Fewer steps.** Several seams went away when the corner lost its own processing and shared one rule with the rest. See [joining surveys](../../Topics/surveys.md).

## Counts that are easy to mix up

From the Earth the path has 5 periods of retrograde motion in ecliptic longitude (the last is cut by the end of the data) and crosses itself 6 times. From the Sun both counts are 0. The angle between the two directions never exceeds arcsin(R/r), with R the distance of the Earth from the Sun and r that of the comet. That is geometry computed from JPL positions, not a measurement on the images.

## Rights

Name the sources next to the picture. NSNS by Stefan Ziegenbalg is CC BY-NC-SA 4.0: no commercial use, and derived pictures carry the same licence. The LCO images are also non-commercial. The full terms of CTA-FRAM, SHASSA and ATLAS were not checked. Git holds no survey image and no finished picture.
