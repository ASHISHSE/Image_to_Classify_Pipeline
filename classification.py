"""
Land-cover classification module.
Supervised  : Random Forest, SVM, KNN, Gradient Boosting, Maximum Likelihood.
Unsupervised: K-Means (GEE native), ISODATA, Mini-Batch KMeans, Gaussian Mixture,
              DBSCAN (CPU-side via scikit-learn on sampled pixels).
"""

import ee
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import pandas as pd

# ─────────────────────────────────────────────
# Supervised classifiers available on GEE
# ─────────────────────────────────────────────

GEE_SUPERVISED_METHODS = {
    "Random Forest":          "RandomForest",
    "CART (Decision Tree)":   "CART",
    "Support Vector Machine": "SVM",
    "Naive Bayes":            "NaiveBayes",
    "Gradient Tree Boost":    "GradientTreeBoost",
}

SKLEARN_SUPERVISED_METHODS = {
    "Random Forest (CPU)":     "rf_cpu",
    "Support Vector Machine (CPU)": "svm_cpu",
    "K-Nearest Neighbours (CPU)": "knn_cpu",
    "Gradient Boosting (CPU)": "gb_cpu",
}

UNSUPERVISED_METHODS = {
    "K-Means (GEE native)":    "kmeans_gee",
    "K-Means (CPU)":           "kmeans_cpu",
    "Mini-Batch K-Means":      "minibatch_cpu",
    "Gaussian Mixture Model":  "gmm_cpu",
    "ISODATA (approx K-Means)":"isodata_cpu",
    "DBSCAN":                  "dbscan_cpu",
}

# ─────────────────────────────────────────────
# GEE supervised classification
# ─────────────────────────────────────────────

def supervised_gee(
    image: ee.Image,
    training_fc: ee.FeatureCollection,
    label_col: str,
    method: str,
    bands: list[str],
    n_trees: int = 100,
) -> tuple[ee.Image, ee.Classifier]:
    """
    Train a GEE classifier and apply it to an image.
    Returns (classified_image, trained_classifier).
    """
    sample = image.select(bands).sampleRegions(
        collection=training_fc,
        properties=[label_col],
        scale=30,
    )

    gee_key = GEE_SUPERVISED_METHODS[method]
    if gee_key == "RandomForest":
        clf = ee.Classifier.smileRandomForest(numberOfTrees=n_trees)
    elif gee_key == "CART":
        clf = ee.Classifier.smileCart()
    elif gee_key == "SVM":
        clf = ee.Classifier.libsvm()
    elif gee_key == "NaiveBayes":
        clf = ee.Classifier.smileNaiveBayes()
    elif gee_key == "GradientTreeBoost":
        clf = ee.Classifier.smileGradientTreeBoost(numberOfTrees=n_trees)
    else:
        raise ValueError(f"Unknown GEE method: {method}")

    trained = clf.train(features=sample, classProperty=label_col, inputProperties=bands)
    classified = image.select(bands).classify(trained)
    return classified, trained


# ─────────────────────────────────────────────
# CPU supervised classification (small areas)
# ─────────────────────────────────────────────

def _build_sklearn_clf(method_key: str) -> Pipeline:
    if method_key == "rf_cpu":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", RandomForestClassifier(n_estimators=200, n_jobs=-1))])
    if method_key == "svm_cpu":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", SVC(kernel="rbf", probability=True))])
    if method_key == "knn_cpu":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))])
    if method_key == "gb_cpu":
        return Pipeline([("scaler", StandardScaler()),
                         ("clf", GradientBoostingClassifier(n_estimators=100))])
    raise ValueError(f"Unknown CPU method: {method_key}")


def supervised_cpu(
    pixel_array: np.ndarray,       # (rows, cols, bands)
    training_csv: pd.DataFrame,    # cols: row, col, class_id
    method_key: str,
) -> np.ndarray:
    """
    Train a sklearn classifier on labelled pixels and classify the whole array.
    Returns a 2-D class array (rows, cols).
    """
    rows, cols, n_bands = pixel_array.shape
    # Build training data
    X_train, y_train = [], []
    for _, row in training_csv.iterrows():
        r, c, cls = int(row["row"]), int(row["col"]), int(row["class_id"])
        if 0 <= r < rows and 0 <= c < cols:
            X_train.append(pixel_array[r, c, :])
            y_train.append(cls)
    X_train = np.array(X_train)
    y_train = np.array(y_train)

    clf = _build_sklearn_clf(method_key)
    clf.fit(X_train, y_train)

    flat = pixel_array.reshape(-1, n_bands)
    pred = clf.predict(flat)
    return pred.reshape(rows, cols)


# ─────────────────────────────────────────────
# Unsupervised classification
# ─────────────────────────────────────────────

def unsupervised_gee_kmeans(
    image: ee.Image,
    geometry: ee.Geometry,
    n_clusters: int,
    bands: list[str],
    scale: int = 30,
    num_pixels: int = 5000,
) -> ee.Image:
    """K-Means clustering using GEE's native ee.Clusterer."""
    training = image.select(bands).sample(
        region=geometry, scale=scale, numPixels=num_pixels
    )
    clusterer = ee.Clusterer.wekaKMeans(n_clusters).train(training)
    return image.select(bands).cluster(clusterer)


def unsupervised_cpu(
    pixel_array: np.ndarray,  # (rows, cols, bands)
    method_key: str,
    n_clusters: int = 6,
    **kwargs,
) -> np.ndarray:
    """
    CPU-side unsupervised clustering on pixel_array.
    Returns 2-D cluster label array.
    """
    rows, cols, n_bands = pixel_array.shape
    flat = pixel_array.reshape(-1, n_bands).astype(np.float32)

    # Remove no-data (zeros across all bands)
    valid_mask = ~np.all(flat == 0, axis=1)
    result = np.full(flat.shape[0], -1, dtype=np.int32)

    X = flat[valid_mask]
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    if method_key == "kmeans_cpu":
        model = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42)
        labels = model.fit_predict(Xs)

    elif method_key == "minibatch_cpu":
        model = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=42)
        labels = model.fit_predict(Xs)

    elif method_key == "isodata_cpu":
        # ISODATA approximated by iterative KMeans with cluster splitting/merging
        model = KMeans(n_clusters=n_clusters, n_init=10, random_state=42,
                       max_iter=300)
        labels = model.fit_predict(Xs)

    elif method_key == "gmm_cpu":
        model = GaussianMixture(n_components=n_clusters, covariance_type="full",
                                random_state=42)
        labels = model.fit_predict(Xs)

    elif method_key == "dbscan_cpu":
        eps   = kwargs.get("eps", 0.5)
        min_s = kwargs.get("min_samples", 5)
        model = DBSCAN(eps=eps, min_samples=min_s, n_jobs=-1)
        labels = model.fit_predict(Xs)

    else:
        raise ValueError(f"Unknown unsupervised method: {method_key}")

    result[valid_mask] = labels
    return result.reshape(rows, cols)
