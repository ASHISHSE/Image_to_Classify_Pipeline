"""
Image processing: FCC composites and all major spectral indices.
Works with both GEE ee.Image objects and NumPy arrays (rasterio-loaded).
"""

import ee
import numpy as np

# ─────────────────────────────────────────────
# Band aliases per satellite
# ─────────────────────────────────────────────

BAND_MAP = {
    "Sentinel-2 (10 m, SR)": {
        "blue": "B2", "green": "B3", "red": "B4",
        "rededge1": "B5", "rededge2": "B6", "rededge3": "B7",
        "nir": "B8", "nir_narrow": "B8A", "swir1": "B11", "swir2": "B12",
    },
    "Landsat 9 (30 m, SR)": {
        "blue": "SR_B2", "green": "SR_B3", "red": "SR_B4",
        "nir": "SR_B5", "swir1": "SR_B6", "swir2": "SR_B7",
    },
    "Landsat 8 (30 m, SR)": {
        "blue": "SR_B2", "green": "SR_B3", "red": "SR_B4",
        "nir": "SR_B5", "swir1": "SR_B6", "swir2": "SR_B7",
    },
    "Landsat 7 (30 m, SR)": {
        "blue": "SR_B1", "green": "SR_B2", "red": "SR_B3",
        "nir": "SR_B4", "swir1": "SR_B5", "swir2": "SR_B7",
    },
    "MODIS Terra (500 m)": {
        "red": "sur_refl_b01", "nir": "sur_refl_b02",
        "blue": "sur_refl_b03", "green": "sur_refl_b04",
        "swir1": "sur_refl_b06", "swir2": "sur_refl_b07",
    },
}

# ─────────────────────────────────────────────
# FCC presets (displayed as NIR-R-G by default)
# ─────────────────────────────────────────────

FCC_PRESETS = {
    "FCC (NIR-Red-Green)":    ["nir",   "red",   "green"],
    "FCC (SWIR1-NIR-Red)":    ["swir1", "nir",   "red"],
    "FCC (SWIR2-SWIR1-NIR)":  ["swir2", "swir1", "nir"],
    "True Color (Red-Green-Blue)": ["red", "green", "blue"],
}

# ─────────────────────────────────────────────
# Index catalogue
# ─────────────────────────────────────────────

INDICES = {
    # Vegetation
    "NDVI":     {"formula": "(NIR - Red) / (NIR + Red)",
                 "needs": ["nir", "red"], "range": (-1, 1)},
    "EVI":      {"formula": "2.5*(NIR-Red)/(NIR+6*Red-7.5*Blue+1)",
                 "needs": ["nir", "red", "blue"], "range": (-1, 1)},
    "SAVI":     {"formula": "1.5*(NIR-Red)/(NIR+Red+0.5)",
                 "needs": ["nir", "red"], "range": (-1, 1)},
    "MSAVI2":   {"formula": "(2*NIR+1-sqrt((2*NIR+1)^2-8*(NIR-Red)))/2",
                 "needs": ["nir", "red"], "range": (-1, 1)},
    "NDRE":     {"formula": "(NIR - RedEdge1) / (NIR + RedEdge1)",
                 "needs": ["nir", "rededge1"], "range": (-1, 1)},
    "GNDVI":    {"formula": "(NIR - Green) / (NIR + Green)",
                 "needs": ["nir", "green"], "range": (-1, 1)},
    "CIgreen":  {"formula": "NIR/Green - 1",
                 "needs": ["nir", "green"], "range": (0, 10)},
    "LAI":      {"formula": "3.618*EVI - 0.118",
                 "needs": ["nir", "red", "blue"], "range": (0, 10)},
    # Water
    "NDWI":     {"formula": "(Green - NIR) / (Green + NIR)",
                 "needs": ["green", "nir"], "range": (-1, 1)},
    "MNDWI":    {"formula": "(Green - SWIR1) / (Green + SWIR1)",
                 "needs": ["green", "swir1"], "range": (-1, 1)},
    "AWEI_sh":  {"formula": "Blue+2.5*Green-1.5*(NIR+SWIR1)-0.25*SWIR2",
                 "needs": ["blue", "green", "nir", "swir1", "swir2"], "range": (-2, 2)},
    # Built-up / Urban
    "NDBI":     {"formula": "(SWIR1 - NIR) / (SWIR1 + NIR)",
                 "needs": ["swir1", "nir"], "range": (-1, 1)},
    "UI":       {"formula": "(SWIR2 - NIR) / (SWIR2 + NIR)",
                 "needs": ["swir2", "nir"], "range": (-1, 1)},
    "NBI":      {"formula": "Red * SWIR1 / NIR",
                 "needs": ["red", "swir1", "nir"], "range": (0, 5)},
    # Soil / Bare Land
    "NDSI_soil":{"formula": "(Red - Blue) / (Red + Blue)",
                 "needs": ["red", "blue"], "range": (-1, 1)},
    "BSI":      {"formula": "(SWIR1+Red-NIR-Blue)/(SWIR1+Red+NIR+Blue)",
                 "needs": ["swir1", "red", "nir", "blue"], "range": (-1, 1)},
    # Burn / Fire
    "NBR":      {"formula": "(NIR - SWIR2) / (NIR + SWIR2)",
                 "needs": ["nir", "swir2"], "range": (-1, 1)},
    "dNBR":     {"formula": "NBR_pre - NBR_post (requires two dates)",
                 "needs": ["nir", "swir2"], "range": (-2, 2)},
    # Snow / Ice
    "NDSI_snow":{"formula": "(Green - SWIR1) / (Green + SWIR1)",
                 "needs": ["green", "swir1"], "range": (-1, 1)},
    # Drought
    "NDDI":     {"formula": "NDVI - NDWI",
                 "needs": ["nir", "red", "green"], "range": (-2, 2)},
    "VCI":      {"formula": "(NDVI-NDVImin)/(NDVImax-NDVImin)*100",
                 "needs": ["nir", "red"], "range": (0, 100)},
    # Geological / Mineral
    "Clay":     {"formula": "SWIR1 / SWIR2",
                 "needs": ["swir1", "swir2"], "range": (0, 5)},
    "Iron":     {"formula": "Red / Blue",
                 "needs": ["red", "blue"], "range": (0, 5)},
    "Ferrous":  {"formula": "SWIR1 / NIR",
                 "needs": ["swir1", "nir"], "range": (0, 5)},
}


def _safe_band(image: ee.Image, bmap: dict, key: str) -> ee.Image:
    """Select band by logical name."""
    return image.select(bmap[key])


def compute_index_gee(
    image: ee.Image,
    index_name: str,
    satellite: str,
) -> ee.Image:
    """Compute a spectral index on a GEE image, returning a single-band image."""
    bmap = BAND_MAP[satellite]
    idx = INDICES[index_name]

    def b(key):
        return _safe_band(image, bmap, key)

    name = index_name

    # ── Vegetation ──
    if name == "NDVI":
        nir, red = b("nir"), b("red")
        return nir.subtract(red).divide(nir.add(red)).rename("NDVI")

    if name == "EVI":
        nir, red, blue = b("nir"), b("red"), b("blue")
        return (nir.subtract(red).multiply(2.5)
                .divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1))
                .rename("EVI"))

    if name == "SAVI":
        nir, red = b("nir"), b("red")
        return (nir.subtract(red).multiply(1.5)
                .divide(nir.add(red).add(0.5)).rename("SAVI"))

    if name == "MSAVI2":
        nir, red = b("nir"), b("red")
        inner = (nir.multiply(2).add(1)).pow(2).subtract(nir.subtract(red).multiply(8))
        return nir.multiply(2).add(1).subtract(inner.sqrt()).divide(2).rename("MSAVI2")

    if name == "NDRE":
        nir, re1 = b("nir"), b("rededge1")
        return nir.subtract(re1).divide(nir.add(re1)).rename("NDRE")

    if name == "GNDVI":
        nir, grn = b("nir"), b("green")
        return nir.subtract(grn).divide(nir.add(grn)).rename("GNDVI")

    if name == "CIgreen":
        nir, grn = b("nir"), b("green")
        return nir.divide(grn).subtract(1).rename("CIgreen")

    if name == "LAI":
        evi = compute_index_gee(image, "EVI", satellite)
        return evi.multiply(3.618).subtract(0.118).rename("LAI")

    # ── Water ──
    if name == "NDWI":
        grn, nir = b("green"), b("nir")
        return grn.subtract(nir).divide(grn.add(nir)).rename("NDWI")

    if name == "MNDWI":
        grn, sw1 = b("green"), b("swir1")
        return grn.subtract(sw1).divide(grn.add(sw1)).rename("MNDWI")

    if name == "AWEI_sh":
        bl, grn, nir, sw1, sw2 = b("blue"), b("green"), b("nir"), b("swir1"), b("swir2")
        return (bl.add(grn.multiply(2.5))
                .subtract(nir.add(sw1).multiply(1.5))
                .subtract(sw2.multiply(0.25))
                .rename("AWEI_sh"))

    # ── Built-up ──
    if name == "NDBI":
        sw1, nir = b("swir1"), b("nir")
        return sw1.subtract(nir).divide(sw1.add(nir)).rename("NDBI")

    if name == "UI":
        sw2, nir = b("swir2"), b("nir")
        return sw2.subtract(nir).divide(sw2.add(nir)).rename("UI")

    if name == "NBI":
        red, sw1, nir = b("red"), b("swir1"), b("nir")
        return red.multiply(sw1).divide(nir).rename("NBI")

    # ── Soil ──
    if name == "NDSI_soil":
        red, bl = b("red"), b("blue")
        return red.subtract(bl).divide(red.add(bl)).rename("NDSI_soil")

    if name == "BSI":
        sw1, red, nir, bl = b("swir1"), b("red"), b("nir"), b("blue")
        return (sw1.add(red).subtract(nir).subtract(bl)
                .divide(sw1.add(red).add(nir).add(bl)).rename("BSI"))

    # ── Burn ──
    if name == "NBR":
        nir, sw2 = b("nir"), b("swir2")
        return nir.subtract(sw2).divide(nir.add(sw2)).rename("NBR")

    if name == "dNBR":
        raise ValueError("dNBR needs two images; use compute_dNBR_gee()")

    # ── Snow ──
    if name == "NDSI_snow":
        grn, sw1 = b("green"), b("swir1")
        return grn.subtract(sw1).divide(grn.add(sw1)).rename("NDSI_snow")

    # ── Drought ──
    if name == "NDDI":
        ndvi = compute_index_gee(image, "NDVI", satellite)
        ndwi = compute_index_gee(image, "NDWI", satellite)
        return ndvi.subtract(ndwi).rename("NDDI")

    if name in ("VCI", "Clay", "Iron", "Ferrous"):
        # simplified single-image versions
        if name == "Clay":
            return b("swir1").divide(b("swir2")).rename("Clay")
        if name == "Iron":
            return b("red").divide(b("blue")).rename("Iron")
        if name == "Ferrous":
            return b("swir1").divide(b("nir")).rename("Ferrous")
        if name == "VCI":
            ndvi = compute_index_gee(image, "NDVI", satellite)
            return ndvi.multiply(100).rename("VCI")  # simplified

    raise ValueError(f"Index '{name}' not implemented.")


def compute_dNBR_gee(
    pre: ee.Image, post: ee.Image, satellite: str
) -> ee.Image:
    """Differenced NBR for burn severity mapping."""
    nbr_pre  = compute_index_gee(pre,  "NBR", satellite)
    nbr_post = compute_index_gee(post, "NBR", satellite)
    return nbr_pre.subtract(nbr_post).rename("dNBR")


def get_fcc_params(
    image: ee.Image, preset: str, satellite: str
) -> dict:
    """Return vis params for FCC display."""
    bmap   = BAND_MAP[satellite]
    roles  = FCC_PRESETS[preset]
    # filter to roles available for this sensor
    roles  = [r for r in roles if r in bmap]
    bands  = [bmap[r] for r in roles]
    return {"bands": bands, "min": 0, "max": 3000, "gamma": 1.4}
