"""
Satellite data sources — no Google Earth Engine, no login.
Both Sentinel-2 and Landsat served via Microsoft Planetary Computer STAC
(signed HTTPS COG URLs, readable from anywhere, no credentials needed).
Admin boundaries via GADM.
"""

import requests
import geopandas as gpd
import numpy as np
import io, zipfile
import pystac_client
import planetary_computer as pc
import rasterio
from rasterio.warp import transform_geom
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
    return [b[0], b[1], b[2], b[3]]


# ─────────────────────────────────────────────
# Planetary Computer STAC (Sentinel-2 + Landsat)
# Signed URLs work from any server, no credentials needed.
# ─────────────────────────────────────────────

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

def _pc_search(collection, bbox, start_date, end_date, cloud_pct, limit):
    catalog = pystac_client.Client.open(PC_STAC, modifier=pc.sign_inplace)
    results = catalog.search(
        collections=[collection],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": cloud_pct}},
        max_items=limit,
    )
    items = list(results.items())
    items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100))
    return items

def search_sentinel2(bbox, start_date, end_date, cloud_pct=20, limit=10):
    """Sentinel-2 L2A via Planetary Computer (signed HTTPS COG)."""
    return _pc_search("sentinel-2-l2a", bbox, start_date, end_date, cloud_pct, limit)

def search_landsat(bbox, start_date, end_date, cloud_pct=20, limit=10):
    """Landsat Collection-2 L2 via Planetary Computer (signed HTTPS COG)."""
    return _pc_search("landsat-c2-l2", bbox, start_date, end_date, cloud_pct, limit)


# ─────────────────────────────────────────────
# Band asset keys on Planetary Computer
# Sentinel-2 L2A : B02, B03, B04, B05, B06, B07, B08, B8A, B11, B12
# Landsat C2 L2  : blue, green, red, nir08, swir16, swir22
# ─────────────────────────────────────────────

BAND_ASSETS = {
    "Sentinel-2 L2A": {
        "blue":       ["B02"],
        "green":      ["B03"],
        "red":        ["B04"],
        "rededge1":   ["B05"],
        "rededge2":   ["B06"],
        "rededge3":   ["B07"],
        "nir":        ["B08"],
        "nir_narrow": ["B8A"],
        "swir1":      ["B11"],
        "swir2":      ["B12"],
    },
    "Landsat 8/9 L2": {
        "blue":  ["blue"],
        "green": ["green"],
        "red":   ["red"],
        "nir":   ["nir08"],
        "swir1": ["swir16"],
        "swir2": ["swir22"],
    },
}


def read_band_from_href(href: str, bbox: list, target_shape=(512, 512)) -> np.ndarray:
    geom_wgs84 = mapping(box(*bbox))
    env = rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff,.jp2",
        GDAL_HTTP_UNSAFESSL="YES",
    )
    with env:
        with rasterio.open(href) as src:
            raster_crs = src.crs
            if raster_crs and raster_crs.to_epsg() != 4326:
                geom_native = transform_geom(
                    "EPSG:4326", raster_crs.to_string(), geom_wgs84
                )
            else:
                geom_native = geom_wgs84
            out, _ = rio_mask(src, [geom_native], crop=True, nodata=0, all_touched=True)
            arr = out[0].astype(np.float32)
    valid = arr[arr > 0]
    if valid.size == 0:
        return np.zeros(target_shape, dtype=np.float32)
    p2, p98 = np.percentile(valid, (2, 98))
    if p98 > p2:
        arr = np.clip((arr - p2) / (p98 - p2), 0, 1)
    else:
        arr = np.zeros_like(arr)
    img = PILImage.fromarray((arr * 255).astype(np.uint8))
    img = img.resize((target_shape[1], target_shape[0]), PILImage.BILINEAR)
    return np.array(img).astype(np.float32) / 255.0
