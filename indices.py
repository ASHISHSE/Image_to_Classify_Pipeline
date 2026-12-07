"""
Spectral indices computed on NumPy arrays.
Input: dict of band_name -> 2D float32 array (values 0-1 or raw DN).
"""

import numpy as np

INDICES = {
    # Vegetation
    "NDVI":      {"formula":"(NIR-Red)/(NIR+Red)",          "needs":["nir","red"],              "range":(-1,1)},
    "EVI":       {"formula":"2.5*(NIR-Red)/(NIR+6R-7.5B+1)","needs":["nir","red","blue"],       "range":(-1,1)},
    "SAVI":      {"formula":"1.5*(NIR-Red)/(NIR+Red+0.5)",  "needs":["nir","red"],              "range":(-1,1)},
    "MSAVI2":    {"formula":"(2NIR+1-sqrt((2NIR+1)^2-8(NIR-Red)))/2","needs":["nir","red"],     "range":(-1,1)},
    "GNDVI":     {"formula":"(NIR-Green)/(NIR+Green)",      "needs":["nir","green"],            "range":(-1,1)},
    "NDRE":      {"formula":"(NIR-RE1)/(NIR+RE1)",          "needs":["nir","rededge1"],         "range":(-1,1)},
    "CIgreen":   {"formula":"NIR/Green-1",                  "needs":["nir","green"],            "range":(0,10)},
    # Water
    "NDWI":      {"formula":"(Green-NIR)/(Green+NIR)",      "needs":["green","nir"],            "range":(-1,1)},
    "MNDWI":     {"formula":"(Green-SWIR1)/(Green+SWIR1)",  "needs":["green","swir1"],          "range":(-1,1)},
    "AWEI_sh":   {"formula":"B+2.5G-1.5(NIR+S1)-0.25S2",   "needs":["blue","green","nir","swir1","swir2"],"range":(-2,2)},
    # Built-up
    "NDBI":      {"formula":"(SWIR1-NIR)/(SWIR1+NIR)",      "needs":["swir1","nir"],            "range":(-1,1)},
    "UI":        {"formula":"(SWIR2-NIR)/(SWIR2+NIR)",      "needs":["swir2","nir"],            "range":(-1,1)},
    "NBI":       {"formula":"Red*SWIR1/NIR",                "needs":["red","swir1","nir"],      "range":(0,5)},
    # Soil
    "BSI":       {"formula":"(S1+R-NIR-B)/(S1+R+NIR+B)",   "needs":["swir1","red","nir","blue"],"range":(-1,1)},
    "NDSI_soil": {"formula":"(Red-Blue)/(Red+Blue)",        "needs":["red","blue"],             "range":(-1,1)},
    # Burn
    "NBR":       {"formula":"(NIR-SWIR2)/(NIR+SWIR2)",      "needs":["nir","swir2"],            "range":(-1,1)},
    # Snow
    "NDSI_snow": {"formula":"(Green-SWIR1)/(Green+SWIR1)",  "needs":["green","swir1"],          "range":(-1,1)},
    # Drought
    "NDDI":      {"formula":"NDVI-NDWI",                    "needs":["nir","red","green"],      "range":(-2,2)},
    # Geological
    "Clay":      {"formula":"SWIR1/SWIR2",                  "needs":["swir1","swir2"],          "range":(0,5)},
    "Iron":      {"formula":"Red/Blue",                     "needs":["red","blue"],             "range":(0,5)},
    "Ferrous":   {"formula":"SWIR1/NIR",                    "needs":["swir1","nir"],            "range":(0,5)},
}

FCC_PRESETS = {
    "FCC (NIR-Red-Green)":       ["nir",   "red",   "green"],
    "FCC (SWIR1-NIR-Red)":       ["swir1", "nir",   "red"],
    "FCC (SWIR2-SWIR1-NIR)":     ["swir2", "swir1", "nir"],
    "True Color (Red-Green-Blue)":["red",  "green", "blue"],
}


def _safe(bands: dict, key: str) -> np.ndarray:
    return bands[key].astype(np.float32)


def _norm(a: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Clip + normalise to [0,1] for display."""
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1)


def compute_index(bands: dict, name: str) -> np.ndarray:
    """
    bands: dict of logical_name -> 2D float32 array (already scaled 0..1 or raw reflectance 0..10000).
    Returns a 2D float32 index array.
    """
    b = {k: _safe(bands, k) for k in INDICES[name]["needs"]}

    eps = 1e-9
    n = name

    if n == "NDVI":
        return (b["nir"]-b["red"]) / (b["nir"]+b["red"]+eps)
    if n == "EVI":
        return 2.5*(b["nir"]-b["red"]) / (b["nir"]+6*b["red"]-7.5*b["blue"]+1+eps)
    if n == "SAVI":
        return 1.5*(b["nir"]-b["red"]) / (b["nir"]+b["red"]+0.5+eps)
    if n == "MSAVI2":
        inner = np.sqrt(np.maximum((2*b["nir"]+1)**2 - 8*(b["nir"]-b["red"]), 0))
        return (2*b["nir"]+1-inner) / 2
    if n == "GNDVI":
        return (b["nir"]-b["green"]) / (b["nir"]+b["green"]+eps)
    if n == "NDRE":
        return (b["nir"]-b["rededge1"]) / (b["nir"]+b["rededge1"]+eps)
    if n == "CIgreen":
        return b["nir"] / (b["green"]+eps) - 1
    if n == "NDWI":
        return (b["green"]-b["nir"]) / (b["green"]+b["nir"]+eps)
    if n == "MNDWI":
        return (b["green"]-b["swir1"]) / (b["green"]+b["swir1"]+eps)
    if n == "AWEI_sh":
        return b["blue"]+2.5*b["green"]-1.5*(b["nir"]+b["swir1"])-0.25*b["swir2"]
    if n == "NDBI":
        return (b["swir1"]-b["nir"]) / (b["swir1"]+b["nir"]+eps)
    if n == "UI":
        return (b["swir2"]-b["nir"]) / (b["swir2"]+b["nir"]+eps)
    if n == "NBI":
        return b["red"]*b["swir1"] / (b["nir"]+eps)
    if n == "BSI":
        return (b["swir1"]+b["red"]-b["nir"]-b["blue"]) / (b["swir1"]+b["red"]+b["nir"]+b["blue"]+eps)
    if n == "NDSI_soil":
        return (b["red"]-b["blue"]) / (b["red"]+b["blue"]+eps)
    if n == "NBR":
        return (b["nir"]-b["swir2"]) / (b["nir"]+b["swir2"]+eps)
    if n == "NDSI_snow":
        return (b["green"]-b["swir1"]) / (b["green"]+b["swir1"]+eps)
    if n == "NDDI":
        ndvi = (b["nir"]-b["red"]) / (b["nir"]+b["red"]+eps)
        ndwi = (b["green"]-b["nir"]) / (b["green"]+b["nir"]+eps)
        return ndvi - ndwi
    if n == "Clay":
        return b["swir1"] / (b["swir2"]+eps)
    if n == "Iron":
        return b["red"] / (b["blue"]+eps)
    if n == "Ferrous":
        return b["swir1"] / (b["nir"]+eps)
    raise ValueError(f"Unknown index: {name}")


def index_to_rgb(arr: np.ndarray, lo: float, hi: float,
                 cmap_name: str = "RdYlGn") -> np.ndarray:
    """Return H×W×3 uint8 for display."""
    import matplotlib as mpl
    cmap = mpl.colormaps[cmap_name]
    normed = _norm(arr, lo, hi)
    rgba = cmap(normed)
    return (rgba[:, :, :3] * 255).astype(np.uint8)


def build_fcc(bands: dict, preset: str, available_keys: list) -> np.ndarray:
    """
    Return H×W×3 uint8 RGB array for a FCC preset.
    Missing bands are filled with zeros.
    """
    roles = FCC_PRESETS[preset]
    channels = []
    h, w = None, None
    for r in roles:
        if r in available_keys and r in bands:
            ch = bands[r].astype(np.float32)
            if h is None:
                h, w = ch.shape
            p2, p98 = np.percentile(ch[ch > 0], (2, 98)) if ch.any() else (0, 1)
            ch = np.clip((ch - p2) / max(p98 - p2, 1e-9), 0, 1)
            channels.append((ch * 255).astype(np.uint8))
        else:
            if h is not None:
                channels.append(np.zeros((h, w), dtype=np.uint8))
    if not channels:
        return np.zeros((256, 256, 3), dtype=np.uint8)
    while len(channels) < 3:
        channels.append(np.zeros_like(channels[0]))
    return np.stack(channels[:3], axis=2)
