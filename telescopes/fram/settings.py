"""The bands of the CTA-FRAM Sky Survey. Values of one target belong in targets/.

Linear images with all their stars, from 135 mm lenses with 14.1 arcsec per pixel. The survey
gives no unit. The servers send double precision, the tiles are stored in single precision.
"""

from Toolkit.hips import Band, Survey

BANDS = {band: Band("fits", 5, True, "kept") for band in ("B", "V", "R")}

SURVEY = Survey(
    "fzu.cz/fzu.cz_P_CTA-FRAM_survey_{band}",
    "CTA-FRAM Sky Survey, copyright Institute of Physics, Czech Academy of Sciences",
    BANDS,
)
