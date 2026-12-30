"""Download NSNS tiles and put them on one frame.

  python -m telescopes.nsns tiles frame.json --order 5
  python -m telescopes.nsns download frame.json --bands vc rgb8 --folder nsns
  python -m telescopes.nsns mosaic frame.json --bands vc rgb8 --folder nsns -o mosaics

FRAME is the output WCS with NAXIS1 and NAXIS2: a JSON file, a FITS image or a text header.
vc, halpha, oiii and sii are linear and free of stars and background. The names with an 8 are
finished pictures. tc8 is the one that keeps its stars. See settings.py for every band.
vc, rgb8 and tc8 go to order 5 (12.9 arcsec per pixel), the others to order 6 (6.4).
Finished tiles are kept, so an interrupted download can be started again.

Northern Sky Narrowband Survey by Stefan Ziegenbalg (simg.de), CC BY-NC-SA 4.0: name the
author, no commercial use, and share derived work under the same licence.
"""

import os
import sys

# The threads each work on their own block. Set before NumPy loads.
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def main(argv=None):
    from Toolkit.hips import command_line
    from telescopes.nsns.settings import SURVEY

    return command_line("nsns", SURVEY, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
