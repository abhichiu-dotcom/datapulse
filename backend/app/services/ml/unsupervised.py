"""K-means clustering and isolation-forest anomaly detection."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score

from ...errors import Unprocessable
from ..jsonsafe import clean
from ..profiling import types_of
from .preprocess import MODEL_TYPES, as_matrix, preprocessor


def _matrix(df: pd.DataFrame, features: list[str]):
    types = types_of(df)
    features = list(dict.fromkeys(features))
    for f in features:
        if types.get(f) not in MODEL_TYPES:
            raise Unprocessable(f"{f} can't be used here.")
    if len(features) < 2:
        raise Unprocessable("Pick at least two features.")
    if len(df) < 30:
        raise Unprocessable("This needs at least 30 rows.")
    X = as_matrix(df, features, types)
    prep = preprocessor(features, types, flag_missing=False)
    return X, prep, np.asarray(prep.fit_transform(X), dtype=float), types, features


def cluster(df: pd.DataFrame, cfg: dict[str, Any], progress: Callable[[int, str], None]):
    X, prep, Z, types, features = _matrix(df, cfg["features"])
    seed = int(cfg.get("seed", 42))
    sample = np.random.default_rng(seed).choice(len(Z), min(2000, len(Z)), replace=False)
    scan, models = [], {}
    ks = range(2, min(9, len(np.unique(Z, axis=0))))
    if not len(ks):
        raise Unprocessable("The rows are too alike to split into groups.")
    for i, k in enumerate(ks):
        progress(int(80 * i / len(ks)), f"Trying {k} groups")
        km = KMeans(k, n_init=10, random_state=seed).fit(Z)
        models[k] = km
        lab = km.labels_[sample]
        scan.append(
            {
                "k": k,
                "inertia": km.inertia_,
                "silhouette": silhouette_score(Z[sample], lab) if len(np.unique(lab)) > 1 else None,
            }
        )
    auto = max(scan, key=lambda s: s["silhouette"] if s["silhouette"] is not None else -1)["k"]
    k = int(cfg.get("k") or auto)
    if k not in models:
        raise Unprocessable(f"Pick between {min(models)} and {max(models)} groups.")
    km = models[k]
    progress(85, "Describing the groups")
    pca = PCA(2, random_state=seed)
    P = pca.fit_transform(Z)
    groups = []
    for g in range(k):
        m = km.labels_ == g
        traits = []
        for f in features:
            if types[f] == "numeric":
                sd = X[f].std()
                if sd and m.sum():
                    traits.append(
                        {
                            "feature": f,
                            "value": X.loc[m, f].mean(),
                            "overall": X[f].mean(),
                            "z": (X.loc[m, f].mean() - X[f].mean()) / sd,
                        }
                    )
            elif types[f] in ("categorical", "boolean"):
                share = X.loc[m, f].value_counts(normalize=True)
                if len(share):
                    base = (X[f] == share.index[0]).mean()
                    traits.append(
                        {
                            "feature": f,
                            "value": share.index[0],
                            "share": share.iloc[0],
                            "overall_share": base,
                            "z": (share.iloc[0] - base) / np.sqrt(max(base * (1 - base), 1e-6)),
                        }
                    )
        groups.append(
            {
                "id": g,
                "size": int(m.sum()),
                "share": m.mean(),
                "traits": sorted(traits, key=lambda t: -abs(t["z"])),
            }
        )
    pick = np.random.default_rng(seed).choice(len(Z), min(1200, len(Z)), replace=False)
    sil = next(s["silhouette"] for s in scan if s["k"] == k)
    notes = [
        "K-means always returns groups, even when none exist. Silhouette runs from -1 to 1; under about 0.25 the groups overlap heavily."
    ]
    gaps = int(X.isna().any(axis=1).sum())
    if gaps:
        notes.append(
            f"{gaps:,} rows had gaps, filled with each column's typical value. That can pull those rows towards the middle."
        )
    artifacts = {
        "scan": scan,
        "auto_k": auto,
        "k": k,
        "groups": groups,
        "explained": pca.explained_variance_ratio_,
        "points": [{"x": P[i, 0], "y": P[i, 1], "g": int(km.labels_[i])} for i in pick],
    }
    run = {
        "model": "kmeans",
        "params": {"k": k},
        "metrics": {"silhouette": sil, "inertia": km.inertia_, "k": k},
        "artifacts": clean(artifacts),
        "bundle": {"model": km, "prep": prep, "features": features},
    }
    return [run], clean(
        {
            "kind": "clustering",
            "primary": "silhouette",
            "higher_is_better": True,
            "best": "kmeans",
            "warnings": notes,
            "n_train": len(Z),
        }
    )


def anomalies(df: pd.DataFrame, cfg: dict[str, Any], progress: Callable[[int, str], None]):
    X, prep, Z, types, features = _matrix(df, cfg["features"])
    share = float(cfg.get("contamination", 0.02))
    if not 0.001 <= share <= 0.2:
        raise Unprocessable("The share of rows to flag must be between 0.1% and 20%.")
    progress(20, "Growing isolation trees")
    iso = IsolationForest(
        n_estimators=300, contamination=share, random_state=int(cfg.get("seed", 42)), n_jobs=-1
    ).fit(Z)
    s = -iso.score_samples(Z)
    flagged = np.flatnonzero(iso.predict(Z) == -1)
    progress(75, "Explaining the unusual rows")
    med = {f: X[f].median() for f in features if types[f] == "numeric"}
    mad = {f: ((X[f] - med[f]).abs().median() * 1.4826) or X[f].std() for f in med}
    freq = {f: X[f].value_counts(normalize=True) for f in features if types[f] in ("categorical", "boolean")}
    rows = []
    for i in flagged[np.argsort(-s[flagged])][:60]:
        why = []
        for f in features:
            v = X.iloc[i][f]
            if pd.isna(v):
                continue
            if f in med and mad[f]:
                z = (v - med[f]) / mad[f]
                if abs(z) > 2:
                    why.append(
                        {
                            "feature": f,
                            "value": v,
                            "typical": med[f],
                            "weight": abs(z),
                            "text": f"{abs(z):.1f} robust SDs {'above' if z > 0 else 'below'} typical",
                        }
                    )
            elif f in freq and freq[f][v] < 0.05:
                why.append(
                    {
                        "feature": f,
                        "value": v,
                        "typical": freq[f].index[0],
                        "weight": 1 / freq[f][v] ** 0.5,
                        "text": f"only {freq[f][v]:.1%} of rows",
                    }
                )
        rows.append(
            {
                "row": int(i),
                "score": s[i],
                "reasons": sorted(why, key=lambda w: -w["weight"])[:4],
                "values": {f: X.iloc[i][f] for f in features},
            }
        )
    counts, edges = np.histogram(s, bins=40)
    artifacts = {"rows": rows, "histogram": {"counts": counts, "edges": edges}, "threshold": -iso.offset_}
    run = {
        "model": "isolation_forest",
        "params": {"contamination": share, "trees": 300},
        "metrics": {"flagged": len(flagged), "share": len(flagged) / len(Z), "max_score": s.max()},
        "artifacts": clean(artifacts),
        "bundle": {"model": iso, "prep": prep, "features": features},
    }
    return [run], clean(
        {
            "kind": "anomaly",
            "primary": "flagged",
            "higher_is_better": True,
            "best": "isolation_forest",
            "n_train": len(Z),
            "warnings": [
                "You chose the share of rows to flag, so the count isn't evidence that this many are wrong. Unusual does not mean incorrect."
            ],
        }
    )
