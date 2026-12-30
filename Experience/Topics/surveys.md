# Wide pictures from sky surveys

[Experience](../README.md) · [Commands](../../Toolkit/ingest.md#sky-surveys) · [C/2017 K2](../Projects/c2017-k2/README.md)

## What each survey can give

| Survey | Linear | Stars | Broad light | Note |
|---|---|---|---|---|
| NSNS DR0.2 `vc`, `halpha`, `oiii`, `sii` | Yes | Removed | Lost beyond about 3° except in H-alpha | North of about −16.7°. Non-commercial |
| CTA-FRAM B, V, R | Yes | Kept | Lost with the sky | 14 arcsec pixels |
| SHASSA H-alpha | Yes | Continuum removed | Kept | 48 arcsec. Divide the HiPS values by 10 for rayleigh |
| Gaia flux maps | Yes | Light of the catalog | Kept | Not a photograph. Gives the glow and its colour |

Read the documentation of a survey before correcting anything. NSNS is already free of stars and background. Compare candidates at the size of the final picture: a small preview made the wrong H-alpha survey look better.

## Joining two surveys

| Seen | Cause | What worked |
|---|---|---|
| Added light far too strong | A guessed factor between surveys | A robust linear fit in the overlap |
| The seam looks broken up | Only 40 % of the fine structure was used, and other light filled the rest | One equation for the whole corner |
| Blacks differ on the two sides | The corner had its own tone steps | Join linear maps, then one set of steps for the whole frame |
| The seam glows | Partly a smooth difference left by the fit | Carry the residual over and let it fade. Limit bright knots first |
| The seam still glows a little | A real object: M24, the Sagittarius star cloud, lies on it | Compare with another survey before correcting |

[`Toolkit.extend`](../../Toolkit/extend.py) does this. If a survey lost its broad light, pass `structure(a, sigma)` with `shapes=True` and give the broad part from another map. A dark cloud then takes a share of the light, so the sum cannot fall below zero.

A line fitted from another line only shows how alike the two usually are. Name it an estimate.

## Stars and colour

- Remove stars with StarNet. A home-made filter with hole filling turned the Lagoon nebula into a flat patch, because its bright knots look like stars.
- Draw stars from their own linear source, brightness and colour apart. One colour number per star, R/B, gave a correlation of 0.96 with the B−V of 3377 catalog stars and no purple or green stars.
- H-alpha alone gives a flat red. [OIII], [SII] and an estimated H-beta bring the hues of a real nebula, and showed the supernova remnant G65.3+5.7.
- Above 150 rayleigh let the lines grow by their logarithm, all by one factor, so the hue stays.
- When a masked version works, try it without masks. The simple version was about 20 lines and looked the same.
- Too much noise reduction took about two thirds of the detail from one corner. Compare the same crop before and after.
