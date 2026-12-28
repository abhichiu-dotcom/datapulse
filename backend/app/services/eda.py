"""Associations, significance tests and chart data. Aggregation happens here, not in the browser."""

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from ..errors import Unprocessable
from .jsonsafe import clean
from .profiling import types_of
from .transform import apply_filters, need

USABLE = ("numeric", "categorical", "boolean")
MAX_PAIR_COLUMNS = 40
MAX_LEVELS = 30


def fdr(pvalues: list[float]) -> list[float]:
    """Benjamini-Hochberg. Testing many pairs guarantees false hits without it."""
    if not pvalues:
        return []
    return stats.false_discovery_control(np.clip(np.nan_to_num(pvalues, nan=1.0), 0, 1), method="bh").tolist()


def correlations(df: pd.DataFrame, method: str = "pearson") -> dict[str, Any]:
    cols = [c for c, t in types_of(df).items() if t == "numeric"][:MAX_PAIR_COLUMNS]
    k = len(cols)
    r = np.eye(k)
    counts = np.zeros((k, k), dtype=int)
    pairs, raw_p = [], []
    fn = stats.pearsonr if method == "pearson" else stats.spearmanr
    for i, j in combinations(range(k), 2):
        d = df[[cols[i], cols[j]]].dropna().astype(float)
        if len(d) < 4 or d.iloc[:, 0].nunique() < 2 or d.iloc[:, 1].nunique() < 2:
            r[i, j] = r[j, i] = np.nan
            continue
        res = fn(d.iloc[:, 0], d.iloc[:, 1])
        r[i, j] = r[j, i] = res.statistic
        counts[i, j] = counts[j, i] = len(d)
        pairs.append({"a": cols[i], "b": cols[j], "r": res.statistic, "n": len(d)})
        raw_p.append(float(res.pvalue))
    for p, raw, adj in zip(pairs, raw_p, fdr(raw_p), strict=True):
        p.update(p=raw, p_adjusted=adj, significant=adj < 0.05)
    pairs.sort(key=lambda p: -abs(p["r"]))
    return clean({"method": method, "columns": cols, "matrix": r, "pairs": pairs})


def _strength(effect: float, scale: tuple[float, float, float]) -> str:
    small, medium, large = scale
    return (
        "strong"
        if effect >= large
        else "moderate"
        if effect >= medium
        else "weak"
        if effect >= small
        else "negligible"
    )


def associate(df: pd.DataFrame, a: str, b: str, types: dict[str, str]) -> dict[str, Any] | None:
    """Pick the test that fits the two column types. Effects are on a 0-1 scale."""
    d = df[[a, b]].dropna()
    if len(d) < 10:
        return None
    ta, tb = types[a], types[b]
    if ta == tb == "numeric":
        res = stats.spearmanr(d[a].astype(float), d[b].astype(float))
        effect = abs(float(res.statistic))
        return {
            "a": a,
            "b": b,
            "kind": "numeric-numeric",
            "test": "Spearman rank correlation",
            "statistic": res.statistic,
            "effect": effect,
            "effect_name": "|ρ|",
            "direction": "positive" if res.statistic > 0 else "negative",
            "p": float(res.pvalue),
            "n": len(d),
            "strength": _strength(effect, (0.1, 0.3, 0.5)),
        }
    if "numeric" in (ta, tb):
        num, cat = (a, b) if ta == "numeric" else (b, a)
        groups = [g.astype(float).to_numpy() for _, g in d.groupby(d[cat].astype(str))[num] if len(g) >= 5]
        if not 2 <= len(groups) <= MAX_LEVELS or np.ptp(np.concatenate(groups)) == 0:
            return None
        h = stats.kruskal(*groups)
        n = sum(map(len, groups))
        effect = max(0.0, float((h.statistic - len(groups) + 1) / (n - len(groups))))  # eta-squared from H
        grouped = d[num].astype(float).groupby(d[cat].astype(str))
        measure, centre = "median", grouped.median().sort_values()
        if centre.iloc[0] == centre.iloc[-1]:  # medians often tie on small counts; means then say more
            measure, centre = "mean", grouped.mean().sort_values()
        return {
            "a": num,
            "b": cat,
            "kind": "numeric-categorical",
            "test": "Kruskal-Wallis",
            "statistic": h.statistic,
            "effect": float(np.sqrt(effect)),
            "effect_name": "η",
            "p": float(h.pvalue),
            "n": n,
            "strength": _strength(effect, (0.01, 0.06, 0.14)),
            "measure": measure,
            "highest": {"group": centre.index[-1], "value": centre.iloc[-1]},
            "lowest": {"group": centre.index[0], "value": centre.iloc[0]},
        }
    table = pd.crosstab(d[a].astype(str), d[b].astype(str))
    if min(table.shape) < 2 or max(table.shape) > MAX_LEVELS:
        return None
    chi2, p, dof, expected = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    rows, cols = table.shape
    phi2 = max(0.0, chi2 / n - (cols - 1) * (rows - 1) / (n - 1))  # Bergsma bias correction
    denom = min(cols - (cols - 1) ** 2 / (n - 1), rows - (rows - 1) ** 2 / (n - 1)) - 1
    effect = float(np.sqrt(phi2 / denom)) if denom > 0 else 0.0
    return {
        "a": a,
        "b": b,
        "kind": "categorical-categorical",
        "test": "Chi-squared",
        "statistic": chi2,
        "effect": effect,
        "effect_name": "Cramér's V",
        "p": float(p),
        "n": int(n),
        "strength": _strength(effect, (0.1, 0.3, 0.5)),
        "caution": "Some expected counts are below 5, so treat the p-value as approximate."
        if (expected < 5).mean() > 0.2
        else None,
    }


def relationships(df: pd.DataFrame, target: str | None = None) -> dict[str, Any]:
    types = types_of(df)
    usable = [c for c, t in types.items() if t in USABLE][:MAX_PAIR_COLUMNS]
    if target:
        need(df, target)
        if types[target] not in USABLE:
            raise Unprocessable(
                f"{target} is a {types[target]} column, so it can't be compared with the others."
            )
        pairs = [(c, target) for c in usable if c != target]
    else:
        pairs = list(combinations(usable, 2))
    found = [r for a, b in pairs if (r := associate(df, a, b, types))]
    for r, adj in zip(found, fdr([r["p"] for r in found]), strict=True):
        r["p_adjusted"] = adj
        r["significant"] = adj < 0.05
    found.sort(key=lambda r: (not r["significant"], -r["effect"]))
    return clean(
        {"tested": len(found), "significant": sum(r["significant"] for r in found), "items": found[:60]}
    )


# --- charts -----------------------------------------------------------------


def _bucket(s: pd.Series, kind: str, limit: int) -> pd.Series:
    if kind == "numeric" and s.nunique() > 12:
        return pd.qcut(s.astype(float), 5, duplicates="drop").astype(str).where(s.notna())
    text = s.astype(object).where(s.notna(), None).map(lambda v: None if v is None else str(v))
    top = text.value_counts().index[:limit]
    return text.where(text.isin(top) | text.isna(), "Other")


def _agg(g: Any, how: str) -> Any:
    return g.size() if how == "count" else getattr(g, how)()


def chart(df: pd.DataFrame, spec: dict[str, Any]) -> dict[str, Any]:
    df = apply_filters(df, spec.get("filters") or [])
    types = types_of(df)
    kind, x = spec["kind"], need(df, spec["x"])
    y = need(df, spec["y"]) if spec.get("y") else None
    color = need(df, spec["color"]) if spec.get("color") else None
    how = spec.get("agg") or "count"
    if len(df) == 0:
        raise Unprocessable("No rows match these filters.")

    def numeric(c: str | None, role: str) -> str:
        if c is None or not pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]):
            raise Unprocessable(f"This chart needs a numeric column for {role}.")
        return c

    if color:  # 4 groups + Other keeps every series distinguishable
        df = df.assign(**{"__c": _bucket(df[color], types[color], 4)})
        color_levels = df["__c"].dropna().value_counts().index.tolist()
        color_levels = [c for c in color_levels if c != "Other"] + (
            ["Other"] if "Other" in color_levels else []
        )
    base = {"kind": kind, "x": x, "y": y, "color": color, "rows": len(df)}

    if kind == "histogram":
        numeric(x, "the horizontal axis")
        v = df[x].dropna().astype(float)
        if v.empty:
            raise Unprocessable(f"{x} has no values here.")
        bins = int(spec.get("bins") or 0) or min(60, max(8, len(np.histogram_bin_edges(v, bins="fd")) - 1))
        edges = np.histogram_bin_edges(v, bins=bins)
        series = color_levels if color else ["All rows"]
        counts = {
            k: np.histogram((df.loc[df["__c"] == k, x] if color else v).dropna().astype(float), bins=edges)[0]
            for k in series
        }
        out = {
            "series": series,
            "bins": [
                {"x0": edges[i], "x1": edges[i + 1], **{k: counts[k][i] for k in series}} for i in range(bins)
            ],
            "summary": {"mean": v.mean(), "median": v.median(), "std": v.std(), "n": len(v)},
        }
        if v.nunique() > 5:
            sample = v.sample(5000, random_state=0) if len(v) > 5000 else v
            grid = np.linspace(edges[0], edges[-1], 80)
            out["density"] = [
                {"x": a, "y": b}
                for a, b in zip(
                    grid, stats.gaussian_kde(sample)(grid) * len(v) * (edges[1] - edges[0]), strict=True
                )
            ]
        return clean(base | out)

    if kind == "scatter":
        numeric(x, "the horizontal axis")
        numeric(y, "the vertical axis")
        if x == y:
            raise Unprocessable("Pick two different columns.")
        d = df.dropna(subset=[x, y])
        if len(d) < 3:
            raise Unprocessable("There are too few rows with both values.")
        fit = None
        if d[x].nunique() > 1 and d[y].nunique() > 1:
            res = stats.linregress(d[x].astype(float), d[y].astype(float))
            xs = np.linspace(float(d[x].min()), float(d[x].max()), 40)
            resid = d[y].astype(float) - (res.slope * d[x].astype(float) + res.intercept)
            s = np.sqrt((resid**2).sum() / (len(d) - 2))
            sxx = ((d[x].astype(float) - d[x].mean()) ** 2).sum()
            half = stats.t.ppf(0.975, len(d) - 2) * s * np.sqrt(1 / len(d) + (xs - d[x].mean()) ** 2 / sxx)
            fit = {
                "slope": res.slope,
                "intercept": res.intercept,
                "r": res.rvalue,
                "r2": res.rvalue**2,
                "p": res.pvalue,
                "line": [
                    {"x": a, "y": m, "lo": m - h, "hi": m + h}
                    for a, m, h in zip(xs, res.slope * xs + res.intercept, half, strict=True)
                ],
            }
        shown = d.sample(1500, random_state=0) if len(d) > 1500 else d
        pts = [
            {"x": a, "y": b, "c": c}
            for a, b, c in zip(
                shown[x], shown[y], shown["__c"] if color else [None] * len(shown), strict=True
            )
        ]
        return clean(base | {"points": pts, "series": color_levels if color else [], "n": len(d), "fit": fit})

    if kind == "box":
        numeric(y, "the vertical axis")
        g = _bucket(df[x], types[x], 12)
        out = []
        for name, v in df[y].groupby(g):
            v = v.dropna().astype(float)
            if len(v) < 3:
                continue
            q1, med, q3 = v.quantile([0.25, 0.5, 0.75])
            inside = v[(v >= q1 - 1.5 * (q3 - q1)) & (v <= q3 + 1.5 * (q3 - q1))]
            far = v[~v.index.isin(inside.index)]
            out.append(
                {
                    "group": name,
                    "n": len(v),
                    "low": inside.min(),
                    "q1": q1,
                    "median": med,
                    "q3": q3,
                    "high": inside.max(),
                    "mean": v.mean(),
                    "outliers": (far.sample(40, random_state=0) if len(far) > 40 else far).tolist(),
                    "outlier_count": len(far),
                }
            )
        return clean(base | {"boxes": sorted(out, key=lambda b: -b["median"])})

    if kind == "bar":
        if how != "count":
            numeric(y, "the value")
        g = _bucket(df[x], types[x], 15)
        if color:
            t = _agg(
                df.groupby([g, "__c"])[y] if y and how != "count" else df.groupby([g, "__c"]), how
            ).unstack("__c")
            t = t.loc[g.value_counts().index.intersection(t.index)]
            return clean(
                base
                | {
                    "agg": how,
                    "series": color_levels,
                    "bars": [{"group": i, **r} for i, r in t.to_dict("index").items()],
                }
            )
        v = _agg(df[y].astype(float).groupby(g) if y and how != "count" else df.groupby(g), how).sort_values(
            ascending=False
        )
        return clean(
            base | {"agg": how, "series": ["value"], "bars": [{"group": i, "value": n} for i, n in v.items()]}
        )

    if kind == "line":
        if types[x] != "datetime":
            raise Unprocessable("A line chart needs a date column for the horizontal axis.")
        if how != "count":
            numeric(y, "the value")
        d = df.dropna(subset=[x])
        span = (d[x].max() - d[x].min()).days
        freq = spec.get("freq") or ("D" if span <= 120 else "W" if span <= 900 else "MS")
        key = pd.Grouper(key=x, freq=freq)
        by = [key, "__c"] if color else key
        v = _agg(d.groupby(by)[y] if y and how != "count" else d.groupby(by), how)
        if color:
            t = v.unstack("__c")
            pts = [{"t": i, **r} for i, r in t.to_dict("index").items()]
        else:
            pts = [{"t": i, "value": n} for i, n in v.items()]
        return clean(
            base | {"agg": how, "freq": freq, "series": color_levels if color else ["value"], "points": pts}
        )
    raise Unprocessable("Unknown chart type.")
