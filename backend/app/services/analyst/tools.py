"""Everything the analyst can look up. Both the LLM and the built-in engine use these same
functions, so every figure in an answer traces back to a computed result."""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from ...errors import Unprocessable
from ..eda import correlations, relationships
from ..jsonsafe import clean
from ..ml.registry import MODELS
from ..ml.supervised import infer_task, suggest_features
from ..ml.unsupervised import anomalies
from ..profiling import MODEL_SAFE, types_of
from ..transform import need


@dataclass
class Context:
    name: str
    df: pd.DataFrame
    profile: dict[str, Any]
    experiments: list[dict[str, Any]]  # finished experiments on this dataset, newest first


def dataset_overview(c: Context) -> dict[str, Any]:
    p = c.profile
    return {
        "name": c.name,
        "rows": p["rows"],
        "duplicates": p["duplicates"],
        "missing_cells": p["missing_cells"],
        "quality": p["quality"],
        "columns": [
            {
                "name": k["name"],
                "type": k["type"],
                "missing_pct": round(k["missing_pct"], 2),
                "unique": k["unique"],
            }
            for k in p["columns"]
        ],
        "recommendations": [
            {"title": r["title"], "why": r["why"], "severity": r["severity"]}
            for r in p["recommendations"][:8]
        ],
    }


def column_details(c: Context, column: str) -> dict[str, Any]:
    need(c.df, column)
    col = next(k for k in c.profile["columns"] if k["name"] == column)
    return {
        **{k: v for k, v in col.items() if k != "stats"},
        "stats": {k: v for k, v in col["stats"].items() if k != "histogram"},
    }


def top_relationships(c: Context, target: str | None = None) -> dict[str, Any]:
    r = relationships(c.df, target or None)
    return {**r, "items": [i for i in r["items"] if i["significant"]][:10]}


def strongest_correlations(c: Context, method: str = "pearson") -> dict[str, Any]:
    r = correlations(c.df, "spearman" if method == "spearman" else "pearson")
    return {"method": r["method"], "pairs": r["pairs"][:10], "numeric_columns": len(r["columns"])}


def unusual_rows(c: Context) -> dict[str, Any]:
    feats = [k for k, t in types_of(c.df).items() if t in MODEL_SAFE]
    outliers = sorted(
        (
            {"column": k["name"], "outliers": k["stats"]["outliers"]}
            for k in c.profile["columns"]
            if k["type"] == "numeric" and k["stats"]["outliers"]
        ),
        key=lambda o: -o["outliers"],
    )
    runs, _ = anomalies(c.df, {"features": feats, "contamination": 0.01}, lambda *_: None)
    return {
        "columns_with_outliers": outliers[:6],
        "flag_share": 0.01,
        "flagged": runs[0]["metrics"]["flagged"],
        "most_unusual": [
            {"row": r["row"] + 1, "reasons": r["reasons"]} for r in runs[0]["artifacts"]["rows"][:5]
        ],
    }


def compare_groups(c: Context, value: str, by: str) -> dict[str, Any]:
    need(c.df, value)
    need(c.df, by)
    t = types_of(c.df)
    if t[by] not in ("categorical", "boolean"):
        raise Unprocessable(f"{by} isn't a category column.")
    s = c.df[value]
    if t[value] == "boolean" or (t[value] == "categorical" and s.nunique() == 2):
        label = _positive(s)
        s, measure = (
            (s.astype(str) == label).where(s.notna()).astype(float) * 100,
            f"% with {value} = {label}",
        )
    elif t[value] == "numeric":
        s, measure = s.astype(float), f"mean {value}"
    else:
        raise Unprocessable(f"{value} needs to be numeric or yes/no.")
    g = (
        s.groupby(c.df[by].astype(object).map(lambda v: None if pd.isna(v) else str(v)))
        .agg(["mean", "median", "count"])
        .sort_values("mean", ascending=False)
        .head(12)
    )
    return {
        "measure": measure,
        "overall": s.mean(),
        "groups": [
            {"group": i, "mean": r["mean"], "median": r["median"], "n": int(r["count"])}
            for i, r in g.iterrows()
        ],
    }


def _positive(s: pd.Series) -> str:
    vals = s.dropna().astype(str)
    return next(
        (v for v in vals.unique() if v.strip().lower() in ("true", "yes", "1", "y")),
        vals.value_counts().index[-1],
    )


def target_drivers(c: Context, target: str) -> dict[str, Any]:
    need(c.df, target)
    s = suggest_features(c.df, target)
    trained = next((e for e in c.experiments if e.get("target") == target and e.get("importance")), None)
    return {
        "target": target,
        "task": s["task"],
        "features": [
            {k: i[k] for k in ("feature", "relevance", "alone", "leak_risk", "reason")}
            for i in s["items"][:8]
        ],
        "alone_metric": s["alone_metric"],
        "associations": top_relationships(c, target)["items"][:8],
        "trained_model": {k: trained[k] for k in ("experiment", "best", "primary", "test", "importance")}
        if trained
        else None,
    }


def model_results(c: Context) -> dict[str, Any]:
    return {"experiments": c.experiments[:5]}


def recommend_models(c: Context, target: str) -> dict[str, Any]:
    t = types_of(c.df)
    task = infer_task(c.df, target, t)
    n = int(c.df[target].notna().sum())
    simple = "logistic" if task == "classification" else "linear"
    order = [simple, "forest", "boosting"] if n >= 500 else [simple, "forest"]
    why = {
        simple: "Start here. It is quick, explainable, and shows whether anything fancier is worth it.",
        "forest": "Picks up curves and interactions with little tuning.",
        "boosting": f"With {n:,} rows there is enough data for it to pay off.",
    }
    out: dict[str, Any] = {
        "target": target,
        "task": task,
        "rows": n,
        "models": [{"model": MODELS[k].label, "why": why[k]} for k in order],
    }
    if task == "classification":
        share = c.df[target].astype(str).where(c.df[target].notna()).value_counts(normalize=True)
        out |= {"smallest_class": share.index[-1], "smallest_class_pct": share.iloc[-1] * 100}
    return out


def likely_target(c: Context) -> str | None:
    """Last trained target, else a column with an outcome-like name, else a yes/no column, else none."""
    for e in c.experiments:
        if e.get("target"):
            return e["target"]
    t = {k["name"]: k["type"] for k in c.profile["columns"]}
    words = (
        "target",
        "label",
        "outcome",
        "churn",
        "default",
        "survived",
        "price",
        "sales",
        "revenue",
        "rentals",
        "score",
        "class",
    )
    ok = [k for k, v in t.items() if v in ("numeric", "boolean", "categorical")]
    return next((k for w in words for k in ok if w in k.lower()), None) or next(
        (k for k in reversed(ok) if t[k] == "boolean"), None
    )


STR = {"type": "string"}
SPECS: dict[str, tuple[Any, str, dict[str, Any], list[str]]] = {
    "dataset_overview": (
        dataset_overview,
        "Shape, column types, missing values, quality score and cleaning advice.",
        {},
        [],
    ),
    "column_details": (column_details, "Descriptive statistics for one column.", {"column": STR}, ["column"]),
    "top_relationships": (
        top_relationships,
        "Statistically significant associations after false-discovery correction. Pass target to focus on one column.",
        {"target": STR},
        [],
    ),
    "strongest_correlations": (
        strongest_correlations,
        "Largest numeric correlations. method is pearson or spearman.",
        {"method": STR},
        [],
    ),
    "unusual_rows": (
        unusual_rows,
        "Rows an isolation forest finds most unusual, with reasons, and outlier counts.",
        {},
        [],
    ),
    "compare_groups": (
        compare_groups,
        "Average of a numeric or yes/no column within each category of another.",
        {"value": STR, "by": STR},
        ["value", "by"],
    ),
    "target_drivers": (
        target_drivers,
        "Which features carry information about a target column.",
        {"target": STR},
        ["target"],
    ),
    "model_results": (model_results, "Metrics from models already trained on this dataset.", {}, []),
    "recommend_models": (
        recommend_models,
        "Which models suit a target column and why.",
        {"target": STR},
        ["target"],
    ),
}


def call(c: Context, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name not in SPECS:
        raise Unprocessable(f"No tool called {name!r}.")
    fn, _, props, required = SPECS[name]
    args = {k: str(v) for k, v in args.items() if k in props and v not in (None, "")}
    if missing := [r for r in required if r not in args]:
        raise Unprocessable(f"{name} needs {missing[0]}.")
    return clean(fn(c, **args))


def finite(x: Any) -> bool:
    return isinstance(x, (int, float)) and np.isfinite(x)
