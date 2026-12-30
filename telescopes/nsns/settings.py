"""The bands of NSNS. Values of one target belong in targets/.

From http://www.simg.de/nebulae3/dr0_2 and the properties file of each HiPS.

The FITS bands are linear, without stars, and already corrected for background. The survey
takes the background of vc, oiii and sii from the darkest places, so smooth structure beyond
about 3 degrees is gone from them. halpha keeps it, because its background comes from the WHAM
survey. Nothing here corrects the background again. vc, the visual continuum, still holds some
[OIII], [SII] and H-beta light. Bright stars leave halos, dark pits and, where the cameras were
saturated, meaningless high values.

The PNG bands are finished 8-bit pictures with a tone curve and a high-pass filter.
"""

from Toolkit.hips import Band, Survey

BANDS = {
    "vc": Band("fits", 5, True, "subtracted", "R/nm", 20, "DR0_2"),
    "halpha": Band("fits", 6, True, "subtracted", "R", 10, "DR0_2"),
    "oiii": Band("fits", 6, True, "subtracted", "R", 10, "DR0_2"),
    "sii": Band("fits", 6, True, "subtracted", "R", 10, "DR0_2"),
    "rgb8": Band("png", 5, False, "partly subtracted", "", 20, "DR0_2"),
    "hbr8": Band("png", 6, False, "partly subtracted", "", 10, "DR0_2"),
    "ohs8": Band("png", 6, False, "only the brightest", "", 10, "DR0_2"),
    # Nearly true colour with all its stars. Only the first release has it.
    "tc8": Band("png", 5, False, "kept", "", 20, "DR0_1"),
}

SURVEY = Survey(
    "simg.de/simg.de_P_NSNS_{release}_{band}",
    "NSNS {release}, Stefan Ziegenbalg (simg.de), CC BY-NC-SA 4.0",
    BANDS,
)
