"""Column typing, descriptive statistics, data-quality score and cleaning advice."""

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from .jsonsafe import clean

MODEL_SAFE = ("numeric", "categorical", "boolean", "datetime")
ID_NAME = re.compile(r"(^|[_\s-])(id|uuid|guid|key|index)$|^id([_\s-]|$)", re.I)


def semantic_type(s: pd.Series) -> str:
    """numeric | categorical | boolean | datetime | text | id | constant"""
    present = s.dropna()
    n, unique = len(present), present.nunique()
    if unique <= 1:
        return "constant"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        if (
            n > 20
            and unique == n
            and pd.api.types.is_integer_dtype(s)
            and (ID_NAME.search(str(s.name)) or (present.sort_values().diff().dropna() == 1).all())
        ):
            return "id"
        return "numeric"
    if n > 20 and unique / n > 0.95:
        return (
            "id" if ID_NAME.search(str(s.name)) or not present.astype(str).str.contains(" ").any() else "text"
        )
    if unique > 50 and unique / n > 0.5:
        return "text"
    return "categorical"


def types_of(df: pd.DataFrame) -> dict[str, str]:
    return {c: semantic_type(df[c]) for c in df.columns}


def iqr_bounds(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def outlier_mask(s: pd.Series) -> pd.Series:
    """Tukey fences. Skipped for near-discrete columns, where the rule means little."""
    x = s.astype(float)
    lo, hi = iqr_bounds(x.dropna())
    if x.nunique() < 10 or lo == hi:
        return pd.Series(False, index=s.index)
    return (x < lo) | (x > hi)


def _numeric_stats(s: pd.Series) -> dict[str, Any]:
    x = s.dropna().astype(float)
    q = x.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
    out = {
        "mean": x.mean(),
        "std": x.std(),
        "min": x.min(),
        "max": x.max(),
        "p5": q[0.05],
        "q1": q[0.25],
        "median": q[0.5],
        "q3": q[0.75],
        "p95": q[0.95],
        "skew": stats.skew(x, bias=False) if len(x) > 2 and x.std() > 0 else None,
        "kurtosis": stats.kurtosis(x, bias=False) if len(x) > 3 and x.std() > 0 else None,
        "zeros": int((x == 0).sum()),
        "negatives": int((x < 0).sum()),
        "outliers": int(outlier_mask(s).sum()),
    }
    counts, edges = np.histogram(x, bins=min(24, max(6, x.nunique())))
    out["histogram"] = {"counts": counts, "edges": edges}
    return out


def _label_variants(s: pd.Series) -> dict[str, list[str]]:
    """Labels that differ only by case or spacing, e.g. 'Basic' / 'basic '."""
    groups: dict[str, list[str]] = {}
    for v in s.dropna().astype(str).unique():
        groups.setdefault(re.sub(r"[\s_-]+", " ", v).strip().lower(), []).append(v)
    return {k: v for k, v in groups.items() if len(v) > 1}


def profile(df: pd.DataFrame) -> dict[str, Any]:
    types = types_of(df)
    n = len(df)
    columns = []
    for c in df.columns:
        s, t = df[c], types[c]
        missing = int(s.isna().sum())
        col: dict[str, Any] = {
            "name": c,
            "type": t,
            "dtype": str(s.dtype),
            "missing": missing,
            "missing_pct": missing / n * 100,
            "unique": int(s.nunique()),
        }
        if t == "numeric":
            col["stats"] = _numeric_stats(s)
        elif t == "datetime":
            col["stats"] = {"min": s.min(), "max": s.max(), "span_days": (s.max() - s.min()).days}
            counts, _ = np.histogram(s.dropna().astype("int64"), bins=24)
            col["stats"]["histogram"] = {"counts": counts}
        elif t in ("categorical", "boolean", "constant"):
            vc = s.dropna().astype(str).value_counts()
            col["stats"] = {
                "top": [{"value": k, "count": int(v)} for k, v in vc.head(12).items()],
                "variants": _label_variants(s) if t == "categorical" else {},
            }
        else:
            present = s.dropna().astype(str)
            col["stats"] = {"mean_length": present.str.len().mean(), "examples": present.head(3).tolist()}
        columns.append(col)

    dup = int(df.duplicated().sum())
    quality = quality_score(df, columns, dup)
    return clean(
        {
            "rows": n,
            "columns": columns,
            "duplicates": dup,
            "missing_cells": int(df.isna().sum().sum()),
            "memory_bytes": int(df.memory_usage(deep=True).sum()),
            "type_counts": pd.Series(types).value_counts().to_dict(),
            "quality": quality,
            "recommendations": recommend(df, columns, dup),
        }
    )


def quality_score(df: pd.DataFrame, columns: list[dict], dup: int) -> dict[str, Any]:
    """Weighted mean of four 0-100 components. Weights are a product choice, shown in the UI."""
    n = len(df)
    completeness = 100 * (1 - df.isna().to_numpy().mean())
    uniqueness = 100 * (1 - dup / n)
    variant_cells = 0
    for c in columns:
        for labels in (c["stats"].get("variants") or {}).values():
            counts = df[c["name"]].astype(str).isin(labels)
            variant_cells += int(counts.sum() - df[c["name"]].astype(str).value_counts()[labels].max())
    text_cells = sum(n for c in columns if c["type"] == "categorical") or 1
    consistency = 100 * (1 - variant_cells / text_cells)
    # Only extreme values (3x IQR) count here: a plain outlier is often real, not an error.
    extreme = total = 0
    for c in columns:
        if c["type"] == "numeric":
            x = df[c["name"]].dropna().astype(float)
            lo, hi = iqr_bounds(x, 3)
            total += len(x)
            if lo != hi and x.nunique() >= 10:
                extreme += int(((x < lo) | (x > hi)).sum())
    plausibility = 100 * (1 - extreme / total) if total else 100.0

    # Small defect rates matter, so each component falls 8 points per 1% of affected cells.
    def scale(v: float) -> float:
        return max(0.0, 100 - 8 * (100 - v))

    parts = [
        ("Completeness", 0.40, scale(completeness), f"{100 - completeness:.1f}% of cells are missing"),
        ("Uniqueness", 0.25, scale(uniqueness), f"{dup:,} duplicate rows"),
        ("Consistency", 0.20, scale(consistency), f"{variant_cells:,} labels differ only by case or spacing"),
        ("Plausibility", 0.15, scale(plausibility), f"{extreme:,} values beyond 3x the interquartile range"),
    ]
    score = sum(w * v for _, w, v, _ in parts)
    return {
        "score": round(score),
        "grade": "Excellent" if score >= 90 else "Good" if score >= 75 else "Fair" if score >= 55 else "Poor",
        "components": [{"name": a, "weight": w, "score": round(v, 1), "detail": d} for a, w, v, d in parts],
    }


def recommend(df: pd.DataFrame, columns: list[dict], dup: int) -> list[dict[str, Any]]:
    """Each recommendation carries the exact operation that would apply it."""
    recs: list[dict[str, Any]] = []

    def add(severity: str, title: str, why: str, op: dict[str, Any]) -> None:
        recs.append(
            {
                "id": f"{op['op']}:{op.get('column', '')}",
                "severity": severity,
                "title": title,
                "why": why,
                "operation": op,
            }
        )

    if dup:
        add(
            "high",
            f"Remove {dup:,} duplicate rows",
            "Exact copies can land in both the training and test sets and make a model look better than it is.",
            {"op": "drop_duplicates"},
        )
    for c in columns:
        name, t, pct = c["name"], c["type"], c["missing_pct"]
        if c["stats"].get("variants"):
            ex = next(iter(c["stats"]["variants"].values()))
            add(
                "high",
                f"Merge label variants in {name}",
                f"{', '.join(repr(e) for e in ex[:3])} look like the same category.",
                {"op": "normalize_labels", "column": name},
            )
        if t == "constant":
            add(
                "low",
                f"Drop {name}",
                "It holds a single value, so it carries no information.",
                {"op": "drop_column", "column": name},
            )
        elif pct > 60:
            add(
                "medium",
                f"Drop {name}",
                f"{pct:.0f}% of its values are missing.",
                {"op": "drop_column", "column": name},
            )
        elif pct > 0 and t == "numeric":
            skew = abs(c["stats"].get("skew") or 0)
            how = "median" if skew > 1 else "mean"
            add(
                "medium" if pct > 5 else "low",
                f"Fill {c['missing']:,} missing values in {name}",
                f"{pct:.1f}% missing. The {how} suits its {'skewed' if skew > 1 else 'fairly even'} shape. "
                "Optional before modelling: the ML Studio fills gaps inside each training fold.",
                {"op": "fill_missing", "column": name, "strategy": how},
            )
        elif pct > 0 and t in ("categorical", "boolean"):
            add(
                "medium" if pct > 5 else "low",
                f"Fill {c['missing']:,} missing values in {name}",
                f"{pct:.1f}% missing. The most common value is a simple default.",
                {"op": "fill_missing", "column": name, "strategy": "mode"},
            )
        if t == "numeric" and c["stats"]["outliers"]:
            x = df[name].dropna().astype(float)
            lo, hi = iqr_bounds(x, 3)
            k = int(((x < lo) | (x > hi)).sum())
            if k and c["unique"] >= 10:
                add(
                    "medium",
                    f"Review {k:,} extreme values in {name}",
                    f"They fall outside {lo:,.4g} to {hi:,.4g}. Cap them only if you believe they are errors.",
                    {"op": "clip_outliers", "column": name, "k": 3},
                )
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(recs, key=lambda r: order[r["severity"]])
