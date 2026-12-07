"""
Land-cover classification on NumPy pixel arrays.
Supervised  : Random Forest, SVM, KNN, Gradient Boosting, Maximum Likelihood
Unsupervised: K-Means, Mini-Batch KMeans, Gaussian Mixture, ISODATA, DBSCAN
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans, MiniBatchKMeans, DBSCAN
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

SUPERVISED_METHODS = {
    "Random Forest":          "rf",
    "Support Vector Machine": "svm",
    "K-Nearest Neighbours":   "knn",
    "Gradient Boosting":      "gb",
    "Maximum Likelihood":     "ml",
}

UNSUPERVISED_METHODS = {
    "K-Means":              "kmeans",
    "Mini-Batch K-Means":   "minibatch",
    "Gaussian Mixture":     "gmm",
    "ISODATA (approx)":     "isodata",
    "DBSCAN":               "dbscan",
}


# ─────────────────────────────────────────────
# Supervised
# ─────────────────────────────────────────────

def _build_clf(key: str):
    if key == "rf":
        return Pipeline([("s", StandardScaler()),
                         ("c", RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42))])
    if key == "svm":
        return Pipeline([("s", StandardScaler()),
                         ("c", SVC(kernel="rbf", probability=True))])
    if key == "knn":
        return Pipeline([("s", StandardScaler()),
                         ("c", KNeighborsClassifier(n_neighbors=5, n_jobs=-1))])
    if key == "gb":
        return Pipeline([("s", StandardScaler()),
                         ("c", GradientBoostingClassifier(n_estimators=100, random_state=42))])
    if key == "ml":
        # Maximum Likelihood: Gaussian per class, predict by log-likelihood
        return "ml"
    raise ValueError(key)


class MaxLikelihood:
    """Simple per-class Gaussian maximum likelihood classifier."""
    def __init__(self):
        self.classes_ = None
        self.means_ = {}
        self.covs_ = {}

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        for c in self.classes_:
            Xc = X[y == c]
            self.means_[c] = Xc.mean(axis=0)
            cov = np.cov(Xc.T) + np.eye(X.shape[1]) * 1e-6
            self.covs_[c] = cov
        return self

    def predict(self, X):
        from scipy.stats import multivariate_normal
        log_probs = np.column_stack([
            multivariate_normal.logpdf(X, mean=self.means_[c], cov=self.covs_[c])
            for c in self.classes_
        ])
        return self.classes_[log_probs.argmax(axis=1)]


def supervised_classify(
    pixel_array: np.ndarray,       # (rows, cols, bands)
    training_df: pd.DataFrame,     # cols: row, col, class_id
    method: str,
) -> np.ndarray:
    """
    Train on labelled pixels and classify the whole image.
    Returns 2D int32 class array (rows, cols).
    """
    rows, cols, n_bands = pixel_array.shape
    key = SUPERVISED_METHODS[method]

    X_train, y_train = [], []
    for _, r in training_df.iterrows():
        ri, ci, cls = int(r["row"]), int(r["col"]), int(r["class_id"])
        if 0 <= ri < rows and 0 <= ci < cols:
            X_train.append(pixel_array[ri, ci, :])
            y_train.append(cls)

    if not X_train:
        raise ValueError("No valid training pixels found.")

    X_train = np.array(X_train)
    y_train = np.array(y_train)
    flat = pixel_array.reshape(-1, n_bands)

    if key == "ml":
        clf = MaxLikelihood()
        clf.fit(X_train, y_train)
        pred = clf.predict(flat)
    else:
        clf = _build_clf(key)
        clf.fit(X_train, y_train)
        pred = clf.predict(flat)

    return pred.reshape(rows, cols).astype(np.int32)


# ─────────────────────────────────────────────
# Unsupervised
# ─────────────────────────────────────────────

def unsupervised_classify(
    pixel_array: np.ndarray,   # (rows, cols, bands)
    method: str,
    n_clusters: int = 6,
    **kwargs,
) -> np.ndarray:
    """
    Cluster pixels. Returns 2D int32 label array.
    """
    rows, cols, n_bands = pixel_array.shape
    flat = pixel_array.reshape(-1, n_bands).astype(np.float32)

    valid = ~np.all(flat == 0, axis=1)
    result = np.full(flat.shape[0], -1, dtype=np.int32)
    X = flat[valid]

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    key = UNSUPERVISED_METHODS[method]

    if key == "kmeans":
        labels = KMeans(n_clusters=n_clusters, n_init="auto", random_state=42).fit_predict(Xs)
    elif key == "minibatch":
        labels = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=42).fit_predict(Xs)
    elif key == "gmm":
        labels = GaussianMixture(n_components=n_clusters, covariance_type="full",
                                 random_state=42).fit_predict(Xs)
    elif key == "isodata":
        # ISODATA approximated by K-Means with higher n_init
        labels = KMeans(n_clusters=n_clusters, n_init=10, max_iter=300,
                        random_state=42).fit_predict(Xs)
    elif key == "dbscan":
        eps       = kwargs.get("eps", 0.5)
        min_samp  = kwargs.get("min_samples", 5)
        labels    = DBSCAN(eps=eps, min_samples=min_samp, n_jobs=-1).fit_predict(Xs)
    else:
        raise ValueError(f"Unknown method: {method}")

    result[valid] = labels
    return result.reshape(rows, cols)
