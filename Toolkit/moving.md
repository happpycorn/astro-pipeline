# Moving objects

[Toolkit](README.md) · [Sky surveys](ingest.md#sky-surveys) · [What went wrong before](../Experience/Topics/moving.md)

From an object name to its nightly images on a wide picture. The complete example is [targets/k2.py](../targets/k2.py).

## 1. Positions

```python
from Toolkit import ephemeris

track = ephemeris.horizons("C/2017 K2", "2018-03-10", "2022-08-20", cache="k2.txt")
ra, dec = track.radec(2459000.5)
```

Positions are for Palomar, every 3 hours. Use `site=` and `step=` for others. The answer is kept in `cache`.

## 2. ZTF images without stars

The track is a CSV file with the columns `jd, ra, dec, mag`. Every step continues where it stopped.

```bash
astro_env/bin/python -m telescopes.ztf scout --track eph.csv --start 2018-03-15 --stop 2022-05-20 -o DIR
```

```bash
astro_env/bin/python -m telescopes.ztf select -o DIR --need 1.5
```

```bash
astro_env/bin/python -m telescopes.ztf download -o DIR
```

```bash
astro_env/bin/python -m telescopes.ztf clean -o DIR
```

`merge` fills masked pixels within a night, and `sheet` shows each night before and after. After `clean`, `select` replaces the exposures that failed, so the three can be repeated.

Look at the sheet. `clean` subtracts the reference image of the same field, masks what is left of bright stars and scores the result. Faint tails need more nights together.

## 3. Nights into layers

Make one `moving.Stamp` per night: north up, one flux unit, core position, weight.

| Function in [moving.py](moving.py) | Use |
|---|---|
| `filled` | Unseen parts of a stamp from the nights within 10 days |
| `coarser` | The scale the picture can show, without cutting a tail |
| `averaged` | Each night with its neighbours, across telescopes |
| `levels` | One brightness curve for all nights |
| `ribbon` | A continuous band along the track. Gaps above the limit stay empty |
| `place` | Separate images |
| `footprint`, `labels`, `dashes`, `draw` | Dates and lines that stay clear of the object |

Screen the layer over the finished sky. Keep it in its own file, so that sky and object can change separately.

## Check

- The number of images and of different dates, printed and written down.
- Light against distance from the core, before and after every step.
- The object on two known dates against an independent ephemeris.
- Averaged nights, interpolated spans and assigned colours named next to the picture.
