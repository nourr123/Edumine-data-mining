"""Segmentation des élèves en profils (K-means, comparé à la CAH).

On regroupe les élèves uniquement sur leur mode de vie et leur contexte,
sans utiliser les notes : on regarde ensuite si les groupes obtenus ont des
taux de réussite différents. Si c'est le cas, le profil "comportemental"
suffit à repérer les élèves à risque dès la rentrée.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "studytime", "failures", "absences", "goout", "Dalc", "Walc",
    "freetime", "famrel", "Medu", "Fedu", "higher", "internet",
]

SEED = 42


@dataclass
class ClusteringResult:
    model: KMeans
    scaler: StandardScaler
    pca: PCA
    labels: np.ndarray
    coords: np.ndarray        # projection ACP en 2D, pour l'affichage
    silhouette: float
    ari_cah: float            # accord entre K-means et la CAH (Ward)
    profiles: pd.DataFrame    # moyenne de chaque variable par groupe
    names: dict               # nom lisible de chaque groupe


def _prepare(df):
    X = df[FEATURES].astype(float).copy()
    # Les absences ont une distribution très étalée : on les compresse
    X["absences"] = np.log1p(X["absences"])
    return X


def scan_k(df, k_values=range(2, 11)):
    """Inertie (méthode du coude) et silhouette pour plusieurs valeurs de k."""
    X = StandardScaler().fit_transform(_prepare(df))
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        rows.append({
            "k": k,
            "inertie": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_),
        })
    return pd.DataFrame(rows)


def _name_cluster(z_row):
    """Donne un nom au groupe à partir de ses traits les plus marqués."""
    traits = {
        ("Walc", 1): "fêtards", ("Dalc", 1): "fêtards",
        ("goout", 1): "très sociables",
        ("studytime", 1): "studieux", ("studytime", -1): "peu de travail",
        ("failures", 1): "déjà en difficulté",
        ("absences", 1): "souvent absents",
        ("Medu", 1): "parents diplômés", ("Fedu", 1): "parents diplômés",
        ("Medu", -1): "milieu modeste", ("Fedu", -1): "milieu modeste",
        ("higher", -1): "sans projet d'études",
        ("famrel", -1): "famille tendue",
        ("internet", -1): "sans internet",
        ("freetime", 1): "beaucoup de temps libre",
    }
    ordered = z_row.abs().sort_values(ascending=False)
    words = []
    for feat in ordered.index:
        key = (feat, int(np.sign(z_row[feat])))
        word = traits.get(key)
        if word and word not in words and abs(z_row[feat]) > 0.35:
            words.append(word)
        if len(words) == 2:
            break
    return ", ".join(words).capitalize() if words else "Profil moyen"


def fit_profiles(df, k=4):
    X_raw = _prepare(df)
    scaler = StandardScaler().fit(X_raw)
    X = scaler.transform(X_raw)

    model = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(X)
    labels = model.labels_

    cah = AgglomerativeClustering(n_clusters=k, linkage="ward").fit(X)
    ari = adjusted_rand_score(labels, cah.labels_)

    pca = PCA(n_components=2, random_state=SEED).fit(X)
    coords = pca.transform(X)

    profiles = df[FEATURES + ["G3", "reussite"]].copy()
    profiles["groupe"] = labels
    profiles = profiles.groupby("groupe").mean()
    profiles["effectif"] = pd.Series(labels).value_counts().sort_index()

    centers_z = pd.DataFrame(model.cluster_centers_, columns=FEATURES)
    names = {g: _name_cluster(centers_z.loc[g]) for g in range(k)}

    return ClusteringResult(
        model=model, scaler=scaler, pca=pca, labels=labels, coords=coords,
        silhouette=silhouette_score(X, labels), ari_cah=ari,
        profiles=profiles, names=names,
    )


def assign(result: ClusteringResult, student: dict) -> int:
    """Groupe le plus proche pour un nouvel élève (dict de variables)."""
    X = _prepare(pd.DataFrame([student]))
    return int(result.model.predict(result.scaler.transform(X))[0])
