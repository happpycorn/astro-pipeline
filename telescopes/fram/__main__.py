"""Download CTA-FRAM tiles and put them on one frame.

  python -m telescopes.fram tiles frame.json --order 5
  python -m telescopes.fram download frame.json --bands R V B --folder fram
  python -m telescopes.fram mosaic frame.json --bands R V B --folder fram -o mosaics

FRAME is the output WCS with NAXIS1 and NAXIS2: a JSON file, a FITS image or a text header.
The bands are linear and keep their stars. They go to order 5 (12.9 arcsec per pixel).
Finished tiles are kept, so an interrupted download can be started again.

CTA-FRAM Sky Survey, copyright Institute of Physics, Czech Academy of Sciences.
"""

import os
import sys

# The threads each work on their own block. Set before NumPy loads.
os.environ["OPENBLAS_NUM_THREADS"] = "1"


def main(argv=None):
    from Toolkit.hips import command_line
    from telescopes.fram.settings import SURVEY

    return command_line("fram", SURVEY, __doc__, argv)


if __name__ == "__main__":
    sys.exit(main())
