# Moving objects

[Experience](../README.md) · [Commands](../../Toolkit/moving.md) · [C/2017 K2](../Projects/c2017-k2/README.md)

Lessons from 596 images of one comet in six archives.

## Choosing the object

- **Loops need ecliptic latitude.** The axis ratio of a loop is about the sine of the latitude, and its size about 1/distance. Pluto, near the ecliptic, gives a flat line.
- Check brightness, declination, unbroken visibility and the background before downloading. Makemake and Haumea had good paths over an empty sky.
- Use two-body motion only to rank candidates. Take positions from Horizons for the observing site, every 3 hours: near the Earth the site shifts K2 by about 4 arcsec.

## The tail was cut and nothing failed

The user saw it. No program had reported an error. The field of the telescopes was not the reason, four of our own steps were:

| Step | What it did | Now |
|---|---|---|
| Averaging nights | A round window that was too small | Whole cutout, with weights |
| Joining nights | A fade that began 8.4 arcmin from the head | No fade |
| `moving.clean` | Took the faint tail for noise | Keep signed pixels, average first, clean after |
| Reducing the scale | A box of equal halves, though the head is not in the middle | `moving.coarser` reaches the farthest corner |

| Time | Tail before | After |
|---|---|---|
| 2018 | 15 arcsec | 40 to 50 arcsec |
| 2019 | 20 arcsec | 90 arcsec |
| 2020 | 35 arcsec | 180 arcsec |
| 2021 April and May | 90 arcsec | 320 arcsec |
| 2022 | Cut by the window | To the edge of the image, 36 to 45 arcmin |

For the next object, plot the light against distance from the head before and after every step. Measure the sky away from the tail. A fitted sky that covers the tail removes it.

## Single nights

- An exposure whose field contains the object can still miss it: gaps, chip edges, masks. Test the pixel, then rank by depth and seeing.
- Subtract a reference image of the same sky. The stars stay and the object moves. StarNet is the wrong tool here, because it can take a small comet for a star.
- A trail filter can take a real tail for a satellite. Protect the head and the tail direction, and look at the contact sheet.
- Low scores are not a reason to delete. Six nights that were proposed for removal were kept after a second look.

## Several telescopes

- Bring them to one zero point and one light curve first. The brightness of zg and zr nights differs.
- `moving.averaged` over neighbouring nights, across sources, removes the step where one telescope follows another.
- Other telescopes closed 5 of the 19 long gaps of ZTF. That was better than drawing a line. A dashed path claims something that nobody observed.
- Archive dates can be wrong by a day. Check the header time against the position of the object: K2 moved about 280 arcsec per day.
