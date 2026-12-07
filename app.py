"""
Satellite Image Viewer, Processor & Classifier.
Streamlit web app with:
- Admin boundary selection (Country → Village, via GADM + GEE)
- Freely available satellite imagery (Sentinel-2, Landsat 7/8/9, MODIS)
- FCC composites and 25+ spectral indices (NDVI, EVI, NDWI, NDBI, NBR, etc.)
- Supervised (RF, SVM, GBT, NB, CART + CPU sklearn) and
  Unsupervised (K-Means, GMM, DBSCAN) classification
- Download classified thematic as GeoTIFF
"""

import streamlit as st
try:
    import geemap.foliumap as geemap          # geemap < 0.30 / Python <= 3.12
except Exception:
    import geemap                              # Python 3.13+ safe fallback
import ee
import pandas as pd
import numpy as np
import io
import json
from datetime import datetime, timedelta

# Local modules
from data_sources import (
    ADMIN_LEVELS,
    get_countries,
    get_admin_units,
    get_gee_geometry,
    SATELLITE_COLLECTIONS,
    fetch_image_collection,
    get_median_composite,
)
from indices import (
    BAND_MAP,
    FCC_PRESETS,
    INDICES,
    compute_index_gee,
    get_fcc_params,
)
from classification import (
    GEE_SUPERVISED_METHODS,
    SKLEARN_SUPERVISED_METHODS,
    UNSUPERVISED_METHODS,
    supervised_gee,
    supervised_cpu,
    unsupervised_gee_kmeans,
    unsupervised_cpu,
)

# ───────────────────────────────────────────────────────────────────
# Initialize Earth Engine
# ───────────────────────────────────────────────────────────────────

@st.cache_resource
def init_ee():
    try:
        ee.Initialize()
    except Exception:
        ee.Authenticate()
        ee.Initialize()

init_ee()

# ───────────────────────────────────────────────────────────────────
# Streamlit layout
# ───────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Satellite Image Analysis", layout="wide")
st.title("🛰️ Satellite Image Viewer, Processor & Classifier")
st.markdown(
    "Freely available satellite data: **Sentinel-2**, **Landsat 7/8/9**, **MODIS**.  \n"
    "Select admin boundaries, view FCC/indices, run supervised/unsupervised classification."
)

# ───────────────────────────────────────────────────────────────────
# Sidebar: Admin boundary selection
# ───────────────────────────────────────────────────────────────────

st.sidebar.header("1️⃣ Administrative Boundary")

level_names = list(ADMIN_LEVELS.keys())
sel_level = st.sidebar.selectbox("Admin Level", level_names, index=3)  # District default
level_code = ADMIN_LEVELS[sel_level]

country_list = get_countries()
sel_country = st.sidebar.selectbox("Country", country_list, index=country_list.index("India") if "India" in country_list else 0)

# Map country name → ISO-3
COUNTRY_ISO = {
    "India": "IND", "USA": "USA", "China": "CHN", "Brazil": "BRA",
    "Australia": "AUS", "United Kingdom": "GBR", "Germany": "DEU",
}
country_code = COUNTRY_ISO.get(sel_country, "IND")

try:
    gdf_admin = get_admin_units(country_code, level_code)
    unit_names = sorted(gdf_admin[f"NAME_{level_code}"].unique()) if f"NAME_{level_code}" in gdf_admin.columns else []
except Exception as e:
    st.sidebar.error(f"Could not load boundaries: {e}")
    unit_names = []

if not unit_names:
    st.warning("No admin units found. Try another level or country.")
    st.stop()

sel_unit = st.sidebar.selectbox(f"{sel_level} Name", unit_names)

# Get geometry
row = gdf_admin[gdf_admin[f"NAME_{level_code}"] == sel_unit].iloc[0]
geometry_ee = get_gee_geometry(row)

# ───────────────────────────────────────────────────────────────────
# Sidebar: Satellite selection
# ───────────────────────────────────────────────────────────────────

st.sidebar.header("2️⃣ Satellite & Date Range")

sat_key = st.sidebar.selectbox("Satellite Collection", list(SATELLITE_COLLECTIONS.keys()))
sat_meta = SATELLITE_COLLECTIONS[sat_key]

# Date range
default_end   = datetime.now()
default_start = default_end - timedelta(days=90)
start_date = st.sidebar.date_input("Start Date", default_start)
end_date   = st.sidebar.date_input("End Date", default_end)

cloud_max = st.sidebar.slider("Max Cloud Cover (%)", 0, 100, 20, step=5)

fetch_btn = st.sidebar.button("Fetch Satellite Data")

if "image_ee" not in st.session_state:
    st.session_state.image_ee = None
    st.session_state.geometry = None
    st.session_state.sat_key  = None
    st.session_state.bands    = []

if fetch_btn:
    with st.spinner("Fetching imagery…"):
        try:
            ic = fetch_image_collection(
                sat_key, geometry_ee,
                start_date.isoformat(), end_date.isoformat(),
                cloud_pct=cloud_max
            )
            count = ic.size().getInfo()
            if count == 0:
                st.warning("No images found in this date range.")
            else:
                composite = get_median_composite(ic, geometry_ee)
                st.session_state.image_ee  = composite
                st.session_state.geometry  = geometry_ee
                st.session_state.sat_key   = sat_key
                st.session_state.bands     = sat_meta["bands"]
                st.success(f"Loaded {count} scene(s) → median composite.")
        except Exception as e:
            st.error(f"Error: {e}")

# ───────────────────────────────────────────────────────────────────
# Main tabs
# ───────────────────────────────────────────────────────────────────

tab_view, tab_indices, tab_classify, tab_download = st.tabs([
    "View FCC", "Compute Indices", "Classify", "Download"
])

# ─── TAB: View FCC ─────────────────────────────────────────────────
with tab_view:
    st.subheader("False Color Composite")
    if st.session_state.image_ee is None:
        st.info("Fetch satellite data first.")
    else:
        fcc_choice = st.selectbox("FCC Preset", list(FCC_PRESETS.keys()))
        vis_params = get_fcc_params(st.session_state.image_ee, fcc_choice, st.session_state.sat_key)

        m1 = geemap.Map()
        m1.centerObject(st.session_state.geometry, zoom=10)
        m1.addLayer(st.session_state.image_ee, vis_params, fcc_choice)
        m1.to_streamlit(height=600)

# ─── TAB: Compute Indices ──────────────────────────────────────────
with tab_indices:
    st.subheader("Spectral Indices")
    if st.session_state.image_ee is None:
        st.info("Fetch satellite data first.")
    else:
        bmap = BAND_MAP[st.session_state.sat_key]
        available_indices = [name for name, cfg in INDICES.items()
                             if all(b in bmap for b in cfg["needs"])]

        idx_choice = st.selectbox("Select Index", ["None"] + available_indices)

        if idx_choice != "None":
            try:
                idx_img = compute_index_gee(st.session_state.image_ee, idx_choice, st.session_state.sat_key)
                rng = INDICES[idx_choice]["range"]
                vis_idx = {"min": rng[0], "max": rng[1],
                           "palette": ["blue", "white", "green"]}

                m2 = geemap.Map()
                m2.centerObject(st.session_state.geometry, zoom=10)
                m2.addLayer(idx_img, vis_idx, idx_choice)
                m2.to_streamlit(height=600)

                st.caption(f"**Formula**: {INDICES[idx_choice]['formula']}")
            except Exception as e:
                st.error(f"Error computing index: {e}")

# ─── TAB: Classify ─────────────────────────────────────────────────
with tab_classify:
    st.subheader("Image Classification")
    if st.session_state.image_ee is None:
        st.info("Fetch satellite data first.")
    else:
        mode = st.radio("Classification Mode", ["Unsupervised", "Supervised"])

        if mode == "Unsupervised":
            st.markdown("**Unsupervised Clustering** (no training data needed).")
            unsup_method = st.selectbox("Method", list(UNSUPERVISED_METHODS.keys()))
            n_clusters = st.slider("Number of Clusters", 2, 15, 6)

            if st.button("Run Unsupervised Classification"):
                with st.spinner("Clustering…"):
                    try:
                        if unsup_method == "K-Means (GEE native)":
                            clustered = unsupervised_gee_kmeans(
                                st.session_state.image_ee,
                                st.session_state.geometry,
                                n_clusters,
                                st.session_state.bands[:3],
                                scale=sat_meta["scale"],
                                num_pixels=5000
                            )
                            vis_cluster = {"min": 0, "max": n_clusters-1,
                                           "palette": ["red","orange","yellow","green","blue","purple"]}
                            m3 = geemap.Map()
                            m3.centerObject(st.session_state.geometry, zoom=10)
                            m3.addLayer(clustered, vis_cluster, "Clusters")
                            m3.to_streamlit(height=600)
                            st.session_state.classified = clustered
                            st.success("Clustering complete!")
                        else:
                            st.info("CPU clustering: download image first, then cluster locally (not fully automated in demo).")
                    except Exception as e:
                        st.error(f"Error: {e}")

        else:  # Supervised
            st.markdown("**Supervised Classification**: upload training data as CSV or GeoJSON.")

            is_gee = st.radio("Run on", ["Google Earth Engine", "Local CPU (sklearn)"])

            training_file = st.file_uploader("Training Data", type=["csv", "geojson", "json"])

            if is_gee == "Google Earth Engine":
                sup_method = st.selectbox("GEE Method", list(GEE_SUPERVISED_METHODS.keys()))
                n_trees = st.slider("Trees (RF/GBT)", 50, 300, 100)
                label_col = st.text_input("Label Column", "class_id")

                if training_file and st.button("Run Supervised (GEE)"):
                    with st.spinner("Training & classifying…"):
                        try:
                            # Parse training file
                            if training_file.name.endswith(".csv"):
                                df = pd.read_csv(training_file)
                                if "lon" not in df.columns or "lat" not in df.columns:
                                    st.error("CSV must have 'lon', 'lat', and label column.")
                                else:
                                    geom_list = [ee.Geometry.Point([r["lon"], r["lat"]]) for _, r in df.iterrows()]
                                    fc = ee.FeatureCollection([
                                        ee.Feature(g, {label_col: int(df.iloc[i][label_col])})
                                        for i, g in enumerate(geom_list)
                                    ])
                            else:  # GeoJSON
                                gj = json.load(training_file)
                                fc = ee.FeatureCollection(gj)

                            bands_to_use = st.session_state.bands[:6]  # limit for speed
                            classified, clf = supervised_gee(
                                st.session_state.image_ee,
                                fc,
                                label_col,
                                sup_method,
                                bands_to_use,
                                n_trees=n_trees
                            )
                            vis_class = {"min": 0, "max": 10,
                                         "palette": ["red","orange","yellow","green","cyan","blue","purple","magenta","pink","brown"]}
                            m4 = geemap.Map()
                            m4.centerObject(st.session_state.geometry, zoom=10)
                            m4.addLayer(classified, vis_class, "Classified")
                            m4.to_streamlit(height=600)
                            st.session_state.classified = classified
                            st.success("Classification complete!")
                        except Exception as e:
                            st.error(f"Error: {e}")
            else:
                cpu_method = st.selectbox("CPU Method", list(SKLEARN_SUPERVISED_METHODS.keys()))
                st.info("CPU supervised: requires pixel array + training CSV with (row, col, class_id). Not fully automated in demo.")
                # In production: download array, merge with training, run supervised_cpu().

# ─── TAB: Download ─────────────────────────────────────────────────
with tab_download:
    st.subheader("Download Outputs")
    if "classified" not in st.session_state or st.session_state.classified is None:
        st.info("No classified output available yet.")
    else:
        st.markdown("**Export classified thematic** to Google Drive or download URL.")
        export_name = st.text_input("Export Filename", "classified_map")
        scale_export = st.number_input("Export Scale (m)", 10, 1000, 30)

        if st.button("Export to Drive"):
            with st.spinner("Exporting to your Drive…"):
                try:
                    task = ee.batch.Export.image.toDrive(
                        image=st.session_state.classified,
                        description=export_name,
                        folder="EarthEngine",
                        fileNamePrefix=export_name,
                        scale=scale_export,
                        region=st.session_state.geometry,
                        fileFormat="GeoTIFF",
                        maxPixels=1e9,
                    )
                    task.start()
                    st.success(f"Export started! Check [Google Drive](https://drive.google.com/) in a few minutes.")
                except Exception as e:
                    st.error(f"Export error: {e}")

        st.markdown("**Or generate a download URL** (may take time for large areas):")
        if st.button("Get Download URL"):
            with st.spinner("Generating download link…"):
                try:
                    url = st.session_state.classified.getDownloadURL({
                        "scale": scale_export,
                        "region": st.session_state.geometry,
                        "format": "GEO_TIFF",
                        "maxPixels": 1e8,
                    })
                    st.markdown(f"[Download GeoTIFF]({url})")
                except Exception as e:
                    st.error(f"Error: {e}")

# ───────────────────────────────────────────────────────────────────
# Footer
# ───────────────────────────────────────────────────────────────────

st.sidebar.markdown("---")
st.sidebar.caption(
    "Built with [Streamlit](https://streamlit.io), "
    "[geemap](https://geemap.org), "
    "[Google Earth Engine](https://earthengine.google.com), "
    "and [scikit-learn](https://scikit-learn.org)."
)
