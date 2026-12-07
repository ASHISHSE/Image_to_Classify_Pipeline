"""
Satellite data sources — no Google Earth Engine, no login.
Sources:
  Sentinel-2 L2A  : Copernicus Data Space STAC (free)
  Landsat 8/9 L2  : Microsoft Planetary Computer STAC (free)
  Admin boundaries: GADM via geodata.ucdavis.edu (free)
"""



import requests
import geopandas as gpd
import numpy as np
import io, zipfile
import pystac_client
import planetary_computer as pc
import rasterio
from rasterio.mask import mask as rio_mask
from shapely.geometry import box, mapping
from PIL import Image as PILImage

# ─────────────────────────────────────────────
# Admin boundaries (GADM)
# ─────────────────────────────────────────────

ADMIN_LEVELS = {
    "Country":  0,
    "State":    1,
    "Division": 2,
    "District": 3,
    "Taluka":   4,
    "Circle":   5,
    "Village":  5,
}

COUNTRY_ISO = {
    "India":"IND","USA":"USA","China":"CHN","Brazil":"BRA",
    "Australia":"AUS","United Kingdom":"GBR","Germany":"DEU",
    "France":"FRA","Japan":"JPN","Canada":"CAN","Russia":"RUS",
    "South Africa":"ZAF","Nigeria":"NGA","Kenya":"KEN",
    "Indonesia":"IDN","Pakistan":"PAK","Bangladesh":"BGD",
    "Sri Lanka":"LKA","Nepal":"NPL","Myanmar":"MMR",
}

def get_countries():
    return sorted(COUNTRY_ISO.keys())

def get_admin_units(country_code: str, level: int) -> gpd.GeoDataFrame:
    gadm_level = min(level, 5)
    url = (f"https://geodata.ucdavis.edu/gadm/gadm4.1/json/"
           f"gadm41_{country_code}_{gadm_level}.json.zip")
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        fname = [n for n in z.namelist() if n.endswith(".json")][0]
        with z.open(fname) as f:
            return gpd.read_file(f)

def get_bbox(gdf_row) -> list:
    b = gdf_row.geometry.bounds
    return [b[0], b[1], b[2], b[3]]   # minx, miny, maxx, maxy


# ─────────────────────────────────────────────
# Sentinel-2 via Copernicus Data Space STAC
# ─────────────────────────────────────────────

CDSE_STAC = "https://stac.dataspace.copernicus.eu/v1"

def search_sentinel2(bbox, start_date, end_date, cloud_pct=20, limit=10):
    catalog = pystac_client.Client.open(CDSE_STAC)
    results = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": cloud_pct}},
        max_items=limit,
    )
    items = list(results.items())
    # sort by cloud cover ascending
    items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100))
    return items


# ─────────────────────────────────────────────
# Landsat 8/9 via Planetary Computer STAC
# ─────────────────────────────────────────────

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

def search_landsat(bbox, start_date, end_date, cloud_pct=20, limit=10):
    catalog = pystac_client.Client.open(PC_STAC, modifier=pc.sign_inplace)
    results = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": cloud_pct}},
        max_items=limit,
    )
    items = list(results.items())
    items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100))
    return items


# ─────────────────────────────────────────────
# Band asset key mappings
# Try multiple spellings — CDSE uses "B02"/"b02", PC uses "blue" etc.
# ─────────────────────────────────────────────

BAND_ASSETS = {
    "Sentinel-2 L2A": {
        "blue":       ["B02_10m","B02_20m","B02_60m","B02","b02"],
        "green":      ["B03_10m","B03_20m","B03_60m","B03","b03"],
        "red":        ["B04_10m","B04_20m","B04_60m","B04","b04"],
        "rededge1":   ["B05_20m","B05_60m","B05","b05"],
        "rededge2":   ["B06_20m","B06_60m","B06","b06"],
        "rededge3":   ["B07_20m","B07_60m","B07","b07"],
        "nir":        ["B08_10m","B08_20m","B08_60m","B08","b08"],
        "nir_narrow": ["B8A_20m","B8A_60m","B8A","b8a"],
        "swir1":      ["B11_20m","B11_60m","B11","b11"],
        "swir2":      ["B12_20m","B12_60m","B12","b12"],
    },
    "Landsat 8/9 L2": {
        "blue":  ["blue",  "SR_B2"],
        "green": ["green", "SR_B3"],
        "red":   ["red",   "SR_B4"],
        "nir":   ["nir08", "SR_B5"],
        "swir1": ["swir16","SR_B6"],
        "swir2": ["swir22","SR_B7"],
    },
}


def read_band_from_href(href: str, bbox: list, target_shape=(512, 512)) -> np.ndarray:
    """
    Open a Cloud-Optimised GeoTIFF (COG) href, clip to bbox,
    resample to target_shape, return float32 array in [0, 1].
    """
    geom = mapping(box(*bbox))
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
    )
    with env:
        with rasterio.open(href) as src:
            out, _ = rio_mask(src, [geom], crop=True, nodata=0, all_touched=True)
            arr = out[0].astype(np.float32)

    # Stretch to [0,1] using 2nd–98th percentile
    valid = arr[arr > 0]
    if valid.size == 0:
        return np.zeros(target_shape, dtype=np.float32)
    p2, p98 = np.percentile(valid, (2, 98))
    if p98 > p2:
        arr = np.clip((arr - p2) / (p98 - p2), 0, 1)
    else:
        arr = np.zeros_like(arr)

    # Resize
    img = PILImage.fromarray((arr * 255).astype(np.uint8))
    img = img.resize((target_shape[1], target_shape[0]), PILImage.BILINEAR)
    return np.array(img).astype(np.float32) / 255.0
