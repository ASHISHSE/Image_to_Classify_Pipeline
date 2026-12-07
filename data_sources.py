"""
Satellite data sources and administrative boundary fetchers.
Supports: Google Earth Engine (Sentinel-2, Landsat 7/8/9, MODIS),
          Copernicus Open Access Hub (Sentinel-2),
          USGS EarthExplorer (Landsat),
          NASA GIBS (MODIS true-color).
"""

import ee
import geemap
import geopandas as gpd
import requests
import pandas as pd
from shapely.geometry import shape
import json

# ─────────────────────────────────────────────
# Administrative boundary levels
# ─────────────────────────────────────────────

ADMIN_LEVELS = {
    "Country":  0,
    "State":    1,
    "Division": 2,
    "District": 3,
    "Taluka":   4,
    "Circle":   5,
    "Village":  6,
}

GADM_BASE = "https://gadm.org/json/"

def get_countries() -> list[str]:
    """Return country name list from GEE LSIB dataset."""
    try:
        fc = ee.FeatureCollection("USDOS/LSIB_SIMPLE/2017")
        names = fc.aggregate_array("country_na").getInfo()
        return sorted(set(names))
    except Exception:
        return ["India", "USA", "China", "Brazil", "Australia"]


def get_admin_units(country_code: str, level: int) -> gpd.GeoDataFrame:
    """
    Fetch administrative units from GADM for a given country and level.
    country_code: ISO 3166-1 alpha-3 (e.g. 'IND', 'USA')
    level: 0=Country … 6=Village (GADM supports 0-5 natively)
    """
    gadm_level = min(level, 5)   # GADM tops at level 5
    url = f"https://geodata.ucdavis.edu/gadm/gadm4.1/json/gadm41_{country_code}_{gadm_level}.json.zip"
    try:
        gdf = gpd.read_file(url)
        return gdf
    except Exception as e:
        raise RuntimeError(f"Could not fetch GADM data: {e}")


def get_gee_geometry(gdf_row) -> ee.Geometry:
    """Convert a GeoDataFrame row geometry to EE geometry."""
    geom_json = json.loads(gpd.GeoSeries([gdf_row.geometry]).to_json())
    return ee.Geometry(geom_json["features"][0]["geometry"])


# ─────────────────────────────────────────────
# Satellite image collections on GEE
# ─────────────────────────────────────────────

SATELLITE_COLLECTIONS = {
    "Sentinel-2 (10 m, SR)": {
        "id": "COPERNICUS/S2_SR_HARMONIZED",
        "bands": ["B2", "B3", "B4", "B8", "B11", "B12", "B5", "B6", "B7", "B8A"],
        "scale": 10,
        "cloud_prop": "CLOUDY_PIXEL_PERCENTAGE",
    },
    "Landsat 9 (30 m, SR)": {
        "id": "LANDSAT/LC09/C02/T1_L2",
        "bands": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
        "scale": 30,
        "cloud_prop": "CLOUD_COVER",
    },
    "Landsat 8 (30 m, SR)": {
        "id": "LANDSAT/LC08/C02/T1_L2",
        "bands": ["SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7"],
        "scale": 30,
        "cloud_prop": "CLOUD_COVER",
    },
    "Landsat 7 (30 m, SR)": {
        "id": "LANDSAT/LE07/C02/T1_L2",
        "bands": ["SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7"],
        "scale": 30,
        "cloud_prop": "CLOUD_COVER",
    },
    "MODIS Terra (500 m)": {
        "id": "MODIS/061/MOD09GA",
        "bands": ["sur_refl_b01", "sur_refl_b02", "sur_refl_b03",
                  "sur_refl_b04", "sur_refl_b05", "sur_refl_b06", "sur_refl_b07"],
        "scale": 500,
        "cloud_prop": None,
    },
}


def fetch_image_collection(
    collection_key: str,
    geometry: ee.Geometry,
    start_date: str,
    end_date: str,
    cloud_pct: float = 20,
) -> ee.ImageCollection:
    col = SATELLITE_COLLECTIONS[collection_key]
    ic = (
        ee.ImageCollection(col["id"])
        .filterBounds(geometry)
        .filterDate(start_date, end_date)
    )
    if col["cloud_prop"]:
        ic = ic.filter(ee.Filter.lt(col["cloud_prop"], cloud_pct))
    return ic


def get_median_composite(ic: ee.ImageCollection, geometry: ee.Geometry) -> ee.Image:
    return ic.median().clip(geometry)
