"""ZTF defaults for search, choice, download and cleaning. Shared paths are in config.py.

Nothing here belongs to one object. A target passes its own values as arguments.
"""

# --- IRSA ---------------------------------------------------------------------

SEARCH_URL = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
DATA_URL = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products"
COLUMNS = (
    "pid,nid,field,ccdid,qid,filtercode,filefracday,obsjd,exptime,infobits,seeing,maglimit,"
    "moonillf,ra1,dec1,ra2,dec2,ra3,dec3,ra4,dec4"
)
SEARCH_DAYS = 20.0  # One query covers this much of the track.
# IRSA answers 503 when it is asked too often. More than three connections make it worse.
CONNECTIONS = 3
ATTEMPTS = 7
WAIT_SEC = 3.0  # Times the number of the attempt.
TIMEOUT = 60

# --- Which exposures ----------------------------------------------------------

FILTERS = ("zr", "zg")
MIN_MAGLIMIT = 19.8
SEEING_COST = 0.4  # Magnitudes of depth that one arcsec of seeing is worth.
ROOM_COST = 2.0  # Magnitudes lost when the object sits on the chip edge.
ROOM_ARCMIN = 1.5  # Free space that the object needs, unless the caller knows better.
CUTOUT_DEG = 0.2

# --- Pixels -------------------------------------------------------------------

ZEROPOINT = 25.0  # Every output has this zero point, per output pixel.
PIXEL_ARCSEC = 1.0  # So a value is also a flux per square arcsec.

# Mask bits, from the BITnn cards of 898 mskimg headers of 2018 to 2022. Bits 1 and 11 only
# mark detected sources. Bits 5, 6 and 12 mark ghosts and halos, which are counted but not
# removed. The meaning of 5 and 6 changed in 2018 and 2019, the others stayed the same.
TRACK_BIT = 0
BAD_BITS = (2, 3, 4, 7, 8, 9, 10)
GHOST_BITS = (5, 6, 12)
SATURATED = 0.8  # Of the SATURATE card. Pixels just below it are no longer linear.

KERNEL_HALF = 6  # Pixels. Kernel that matches the reference to the exposure.
STAMP_HALF = 11  # Pixels around a star used for the fit.
MAX_STARS = 160
VARYING_STARS = 60  # With this many stars the kernel may change linearly across the field.

# --- Masks --------------------------------------------------------------------

OUTLIER_SIGMA = 5.0  # Leftovers sharper than the object.
TRACK_SIGMA = 7.0  # A line across the difference image.
GHOST_PIXELS = 5000  # A detached patch of light below this size is a ghost, not a tail.
CORE_ARCSEC = 10.0  # Nothing is rejected as sharp this close to the core.
SEARCH_ARCSEC = 8.0  # How far the core may lie from its predicted place.
CORE_SIGMA = 5.0  # Weaker than this, the predicted place is used.

EDGE_TAPER = 40.0  # Output pixels over which the weight falls to zero at a chip edge.
SPOT_TAPER = 3.0  # The same at masked stars and trails.

# --- Sky ----------------------------------------------------------------------

SKY_BLOCK = 8  # Pixels. The sky is fitted to medians of such blocks.
OBJECT_ARCSEC = 60.0  # Never used for the sky, whatever the object looks like.

# --- Quality ------------------------------------------------------------------

CLEAN_SCORE = 0.6  # Images above this are good without a look.
