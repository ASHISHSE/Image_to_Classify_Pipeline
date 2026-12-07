"""
Satellite data sources — NO Google Earth Engine required.
Sources:
  Sentinel-2 L2A  : Copernicus Data Space STAC (free, no login)
  Landsat 8/9     : Microsoft Planetary Computer STAC (free, no login)
  MODIS           : NASA GIBS WMS tiles (true-color only)
Admin boundaries  : GADM GeoJSON via geodata.ucdavis.edu (free, no login)
"""

import requests
import geopandas as gpd
import pandas as pd
import numpy as np
import io, zipfile, json
from pathlib import Path
import pystac_client
import planetary_computer as pc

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
    "Village":  5,   # GADM caps at 5
}

COUNTRY_ISO = {
    "India":"IND","USA":"USA","China":"CHN","Brazil":"BRA",
    "Australia":"AUS","United Kingdom":"GBR","Germany":"DEU",
    "France":"FRA","Japan":"JPN","Canada":"CAN","Russia":"RUS",
    "South Africa":"ZAF","Nigeria":"NGA","Kenya":"KEN",
    "Indonesia":"IDN","Pakistan":"PAK","Bangladesh":"BGD",
    "Sri Lanka":"LKA","Nepal":"NPL","Myanmar":"MMR",
}

def get_countries() -> list:
    return sorted(COUNTRY_ISO.keys())


def get_admin_units(country_code: str, level: int) -> gpd.GeoDataFrame:
    gadm_level = min(level, 5)
    url = (f"https://geodata.ucdavis.edu/gadm/gadm4.1/json/"
           f"gadm41_{country_code}_{gadm_level}.json.zip")
    try:
        resp = requests.get(url, timeout=60)
        resp.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
            fname = [n for n in z.namelist() if n.endswith(".json")][0]
            with z.open(fname) as f:
                gdf = gpd.read_file(f)
        return gdf
    except Exception as e:
        raise RuntimeError(f"GADM download failed: {e}")


def get_bbox(gdf_row) -> list:
    """[minx, miny, maxx, maxy] in WGS84."""
    b = gdf_row.geometry.bounds
    return [b[0], b[1], b[2], b[3]]


# ─────────────────────────────────────────────
# Sentinel-2 via Copernicus Data Space STAC
# ─────────────────────────────────────────────

CDSE_STAC = "https://stac.dataspace.copernicus.eu/v1"

def search_sentinel2(bbox, start_date, end_date, cloud_pct=20, limit=10):
    """Return list of STAC items (Sentinel-2 L2A)."""
    catalog = pystac_client.Client.open(CDSE_STAC)
    results = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": cloud_pct}},
        max_items=limit,
    )
    return list(results.items())


# ─────────────────────────────────────────────
# Landsat 8/9 via Planetary Computer STAC
# ─────────────────────────────────────────────

PC_STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"

def search_landsat(bbox, start_date, end_date, cloud_pct=20, limit=10):
    """Return list of signed STAC items (Landsat Collection 2 L2)."""
    catalog = pystac_client.Client.open(
        PC_STAC,
        modifier=pc.sign_inplace,
    )
    results = catalog.search(
        collections=["landsat-c2-l2"],
        bbox=bbox,
        datetime=f"{start_date}/{end_date}",
        query={"eo:cloud_cover": {"lt": cloud_pct}},
        max_items=limit,
    )
    return list(results.items())


# ─────────────────────────────────────────────
# Download a single band as numpy array
# ─────────────────────────────────────────────

import rasterio
from rasterio.mask import mask as rio_mask
from rasterio.warp import calculate_default_transform, reproject, Resampling
from shapely.geometry import box, mapping

def read_band_from_href(href: str, bbox: list, target_shape=(512, 512)) -> np.ndarray:
    """
    Read one band (href) clipped to bbox, resampled to target_shape.
    Returns float32 array normalised to [0,1].
    """
    geom = mapping(box(*bbox))
    with rasterio.open(href) as src:
        out, _ = rio_mask(src, [geom], crop=True, nodata=0)
        arr = out[0].astype(np.float32)
        # scale to 0-1
        p2, p98 = np.percentile(arr[arr > 0], (2, 98)) if arr.any() else (0, 1)
        if p98 > p2:
            arr = np.clip((arr - p2) / (p98 - p2), 0, 1)
        # resize
        from PIL import Image as PILImage
        img = PILImage.fromarray((arr * 255).astype(np.uint8))
        img = img.resize((target_shape[1], target_shape[0]), PILImage.BILINEAR)
        return np.array(img).astype(np.float32) / 255.0


# Band name mappings per collection
BAND_ASSETS = {
    "Sentinel-2 L2A": {
        "blue":"B02","green":"B03","red":"B04",
        "rededge1":"B05","rededge2":"B06","rededge3":"B07",
        "nir":"B08","nir_narrow":"B8A","swir1":"B11","swir2":"B12",
    },
    "Landsat 8/9 L2": {
        "blue":"blue","green":"green","red":"red",
        "nir":"nir08","swir1":"swir16","swir2":"swir22",
    },
}
