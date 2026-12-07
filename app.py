"""
Satellite Image Viewer, Processor & Classifier
No Google Earth Engine. No login required.
Data sources:
  - Sentinel-2 L2A  : Copernicus Data Space STAC (free)
  - Landsat 8/9 L2  : Microsoft Planetary Computer STAC (free)
  - Admin boundaries: GADM (free)
"""

import streamlit as st
import folium
from streamlit_folium import st_folium
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import io
from datetime import datetime, timedelta
from PIL import Image as PILImage
import rasterio
from rasterio.io import MemoryFile

from data_sources import (
    ADMIN_LEVELS, COUNTRY_ISO, get_countries,
    get_admin_units, get_bbox,
    search_sentinel2, search_landsat,
    read_band_from_href, BAND_ASSETS,
)
from indices import (
    INDICES, FCC_PRESETS, compute_index,
    index_to_rgb, build_fcc,
)
from classification import (
    SUPERVISED_METHODS, UNSUPERVISED_METHODS,
    supervised_classify, unsupervised_classify,
)

# ─────────────────────────────────────────────────────────────
st.set_page_config(page_title="Satellite Image Analysis", layout="wide")
st.title("Satellite Image Viewer, Processor & Classifier")
st.caption("Free data: Sentinel-2 (Copernicus), Landsat 8/9 (Planetary Computer), GADM boundaries.")

# ─────────────────────────────────────────────────────────────
# Session state defaults
# ─────────────────────────────────────────────────────────────
for k, v in {
    "bands": {}, "bbox": None, "item": None,
    "source": None, "classified": None,
    "class_meta": None, "pixel_array": None,
    "load_errors": [],
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────
# SIDEBAR: 1. Admin boundary
# ─────────────────────────────────────────────────────────────
st.sidebar.header("1. Administrative Boundary")

sel_country = st.sidebar.selectbox("Country", get_countries(),
    index=get_countries().index("India") if "India" in get_countries() else 0)
country_code = COUNTRY_ISO[sel_country]

level_name = st.sidebar.selectbox("Admin Level", list(ADMIN_LEVELS.keys()), index=3)
level_code = ADMIN_LEVELS[level_name]

@st.cache_data(show_spinner="Loading boundaries...")
def cached_admin(cc, lv):
    return get_admin_units(cc, lv)

try:
    gdf = cached_admin(country_code, level_code)
    col_name = f"NAME_{level_code}"
    if col_name not in gdf.columns:
        col_name = [c for c in gdf.columns if c.startswith("NAME_")][0]
    unit_names = sorted(gdf[col_name].dropna().unique().tolist())
except Exception as e:
    st.sidebar.error(f"Boundary load failed: {e}")
    st.stop()

sel_unit = st.sidebar.selectbox(f"{level_name}", unit_names)
row = gdf[gdf[col_name] == sel_unit].iloc[0]
bbox = get_bbox(row)

# ─────────────────────────────────────────────────────────────
# SIDEBAR: 2. Satellite & date
# ─────────────────────────────────────────────────────────────
st.sidebar.header("2. Satellite & Date Range")

source = st.sidebar.selectbox("Satellite", ["Sentinel-2 L2A", "Landsat 8/9 L2"])

default_end   = datetime.now()
default_start = default_end - timedelta(days=90)
start_date = st.sidebar.date_input("Start Date", default_start)
end_date   = st.sidebar.date_input("End Date",   default_end)
cloud_max  = st.sidebar.slider("Max Cloud %", 0, 100, 20, step=5)

fetch_btn = st.sidebar.button("Search & Load Image")

# ─────────────────────────────────────────────────────────────
# Map: show bbox   (OpenStreetMap — no API key needed)
# ─────────────────────────────────────────────────────────────
cx = (bbox[1] + bbox[3]) / 2
cy = (bbox[0] + bbox[2]) / 2
m = folium.Map(location=[cx, cy], zoom_start=8, tiles="OpenStreetMap")
folium.Rectangle(
    bounds=[[bbox[1], bbox[0]], [bbox[3], bbox[2]]],
    color="blue", fill=True, fill_opacity=0.15,
    tooltip=sel_unit,
).add_to(m)
st_folium(m, height=350, returned_objects=[])

# ─────────────────────────────────────────────────────────────
# Fetch imagery
# ─────────────────────────────────────────────────────────────
if fetch_btn:
    with st.spinner("Searching catalog..."):
        try:
            if source == "Sentinel-2 L2A":
                items = search_sentinel2(
                    bbox, start_date.isoformat(), end_date.isoformat(), cloud_max
                )
            else:
                items = search_landsat(
                    bbox, start_date.isoformat(), end_date.isoformat(), cloud_max
                )

            if not items:
                st.warning("No scenes found. Try a wider date range or higher cloud %.")
            else:
                item = items[0]
                st.session_state.item   = item
                st.session_state.source = source
                st.session_state.bbox   = bbox
                st.session_state.bands  = {}
                st.session_state.load_errors = []

                # Show which asset keys are actually on this item (debug aid)
                available_asset_keys = list(item.assets.keys())

                band_map    = BAND_ASSETS[source]   # {logical: [candidate_keys]}
                prog        = st.progress(0, text="Downloading bands...")
                loaded      = []
                load_errors = []

                for i, (logical, candidate_keys) in enumerate(band_map.items()):
                    href = None
                    matched_key = None
                    for try_key in candidate_keys:
                        if try_key in item.assets:
                            href = item.assets[try_key].href
                            matched_key = try_key
                            break

                    if href is None:
                        load_errors.append(
                            f"{logical}: none of {candidate_keys} found "
                            f"(scene has: {available_asset_keys[:15]})"
                        )
                    else:
                        try:
                            arr = read_band_from_href(href, bbox)
                            st.session_state.bands[logical] = arr
                            loaded.append(f"{logical}({matched_key})")
                        except Exception as ex:
                            load_errors.append(f"{logical}: read error — {ex}")

                    prog.progress((i + 1) / len(band_map))
                prog.empty()

                st.session_state.load_errors = load_errors

                if not st.session_state.bands:
                    st.error(
                        "No bands loaded. The catalog returned a scene but band "
                        "assets could not be read.\n\n"
                        f"**Available asset keys on this scene:** `{available_asset_keys}`\n\n"
                        "Details:\n" + "\n".join(f"- {e}" for e in load_errors)
                    )
                else:
                    # Build pixel stack for classification
                    stack = np.stack(list(st.session_state.bands.values()), axis=2)
                    st.session_state.pixel_array = stack

                    msg = (f"Loaded **{len(loaded)}** band(s) from scene "
                           f"dated {item.datetime.date() if item.datetime else 'unknown'}. "
                           f"Bands: {', '.join(loaded)}")
                    if load_errors:
                        msg += f" ({len(load_errors)} band(s) skipped — expand details below)"
                    st.success(msg)

                    if load_errors:
                        with st.expander("Skipped bands"):
                            for e in load_errors:
                                st.text(e)

        except Exception as e:
            st.error(f"Search/download error: {e}")
            import traceback
            st.code(traceback.format_exc(), language="text")

# ─────────────────────────────────────────────────────────────
# Main tabs
# ─────────────────────────────────────────────────────────────
tab_fcc, tab_idx, tab_cls, tab_dl = st.tabs([
    "View FCC", "Spectral Indices", "Classify", "Download"
])

# ── TAB 1: FCC ───────────────────────────────────────────────
with tab_fcc:
    if not st.session_state.bands:
        st.info("Load an image first.")
    else:
        avail = list(st.session_state.bands.keys())
        valid_presets = {k: v for k, v in FCC_PRESETS.items()
                         if sum(1 for r in v if r in avail) >= 2}
        if not valid_presets:
            st.warning(f"Not enough bands for any FCC. Loaded: {avail}")
        else:
            preset = st.selectbox("FCC Preset", list(valid_presets.keys()))
            rgb = build_fcc(st.session_state.bands, preset, avail)
            st.image(rgb, caption=preset, use_container_width=True)

# ── TAB 2: Indices ───────────────────────────────────────────
with tab_idx:
    if not st.session_state.bands:
        st.info("Load an image first.")
    else:
        avail = set(st.session_state.bands.keys())
        ok_indices = [n for n, cfg in INDICES.items()
                      if all(b in avail for b in cfg["needs"])]
        if not ok_indices:
            st.warning(f"No indices computable. Loaded bands: {sorted(avail)}")
        else:
            idx_name = st.selectbox("Index", ok_indices)
            rng = INDICES[idx_name]["range"]
            cmap_choice = st.selectbox(
                "Colormap",
                ["RdYlGn", "RdYlBu", "viridis", "plasma", "coolwarm", "Spectral"],
            )
            arr = compute_index(st.session_state.bands, idx_name)
            rgb = index_to_rgb(arr, rng[0], rng[1], cmap_choice)
            st.image(rgb, caption=f"{idx_name}  —  {INDICES[idx_name]['formula']}",
                     use_container_width=True)

            fig, ax = plt.subplots(figsize=(4, 0.4))
            fig.patch.set_alpha(0)
            plt.colorbar(
                plt.cm.ScalarMappable(norm=plt.Normalize(rng[0], rng[1]), cmap=cmap_choice),
                cax=ax, orientation="horizontal",
            )
            ax.tick_params(labelsize=7)
            st.pyplot(fig, use_container_width=False)
            plt.close(fig)

# ── TAB 3: Classify ──────────────────────────────────────────
with tab_cls:
    if st.session_state.pixel_array is None:
        st.info("Load an image first.")
    else:
        mode = st.radio("Mode", ["Unsupervised", "Supervised"])

        if mode == "Unsupervised":
            method   = st.selectbox("Method", list(UNSUPERVISED_METHODS.keys()))
            n_cls    = st.slider("Clusters", 2, 15, 6)
            dbscan_eps, dbscan_min = 0.5, 5
            if method == "DBSCAN":
                dbscan_eps = st.slider("eps", 0.1, 2.0, 0.5, 0.1)
                dbscan_min = st.slider("min_samples", 2, 20, 5)

            if st.button("Run Unsupervised"):
                with st.spinner("Clustering..."):
                    labels = unsupervised_classify(
                        st.session_state.pixel_array, method, n_cls,
                        eps=dbscan_eps, min_samples=dbscan_min,
                    )
                    st.session_state.classified = labels
                    st.session_state.class_meta = {"n": int(labels.max() + 1)}
                    st.success("Done.")

        else:
            method = st.selectbox("Method", list(SUPERVISED_METHODS.keys()))
            st.markdown("Upload CSV with columns: `row`, `col`, `class_id`")
            tfile = st.file_uploader("Training CSV", type=["csv"])

            if tfile and st.button("Run Supervised"):
                with st.spinner("Training & classifying..."):
                    df = pd.read_csv(tfile)
                    if not {"row", "col", "class_id"}.issubset(df.columns):
                        st.error("CSV must have columns: row, col, class_id")
                    else:
                        labels = supervised_classify(
                            st.session_state.pixel_array, df, method
                        )
                        st.session_state.classified = labels
                        st.session_state.class_meta = {"n": int(np.unique(labels).size)}
                        st.success("Done.")

        if st.session_state.classified is not None:
            lbl = st.session_state.classified
            n_colors = max(int(lbl.max()) + 2, 2)
            cmap_cls = mpl.colormaps["tab20"].resampled(n_colors)
            normed   = (lbl - lbl.min()) / max(lbl.max() - lbl.min(), 1)
            rgb_cls  = (cmap_cls(normed)[:, :, :3] * 255).astype(np.uint8)
            st.image(rgb_cls, caption="Classification output", use_container_width=True)

            unique_cls  = sorted(np.unique(lbl[lbl >= 0]).tolist())
            cols_leg    = st.columns(min(len(unique_cls), 8))
            for i, cls_id in enumerate(unique_cls):
                color = cmap_cls(int(cls_id) / max(n_colors - 1, 1))
                hex_c = "#{:02x}{:02x}{:02x}".format(
                    int(color[0]*255), int(color[1]*255), int(color[2]*255))
                cols_leg[i % len(cols_leg)].markdown(
                    f'<span style="background:{hex_c};padding:2px 8px;border-radius:4px;'
                    f'color:#fff;font-size:12px">Class {cls_id}</span>',
                    unsafe_allow_html=True,
                )

# ── TAB 4: Download ──────────────────────────────────────────
with tab_dl:
    if st.session_state.classified is None:
        st.info("Run classification first.")
    else:
        lbl   = st.session_state.classified
        fname = st.text_input("Filename (no extension)", "classified_map")

        n_colors = max(int(lbl.max()) + 2, 2)
        cmap_dl  = mpl.colormaps["tab20"].resampled(n_colors)
        normed   = (lbl - lbl.min()) / max(lbl.max() - lbl.min(), 1)
        rgb_dl   = (cmap_dl(normed)[:, :, :3] * 255).astype(np.uint8)
        img_pil  = PILImage.fromarray(rgb_dl)
        buf_png  = io.BytesIO()
        img_pil.save(buf_png, format="PNG")
        st.download_button("Download PNG", buf_png.getvalue(),
                           file_name=f"{fname}.png", mime="image/png")

        if st.session_state.bbox:
            bb = st.session_state.bbox
            h, w = lbl.shape
            transform = rasterio.transform.from_bounds(bb[0], bb[1], bb[2], bb[3], w, h)
            buf_tif = io.BytesIO()
            with MemoryFile() as mf:
                with mf.open(driver="GTiff", height=h, width=w,
                             count=1, dtype=rasterio.int32,
                             crs="EPSG:4326", transform=transform) as ds:
                    ds.write(lbl.astype(np.int32), 1)
                buf_tif.write(mf.read())
            st.download_button("Download GeoTIFF", buf_tif.getvalue(),
                               file_name=f"{fname}.tif", mime="image/tiff")

        st.caption("GeoTIFF: WGS84 (EPSG:4326), single band, integer class IDs.")

st.sidebar.markdown("---")
st.sidebar.caption(
    "Data: [Copernicus Data Space](https://dataspace.copernicus.eu) · "
    "[Planetary Computer](https://planetarycomputer.microsoft.com) · "
    "[GADM](https://gadm.org)"
)

