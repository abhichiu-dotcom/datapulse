"""Filtering, sorting and cleaning. Operations are data, never code: nothing is eval'd."""

from typing import Any

import numpy as np
import pandas as pd

from ..errors import Unprocessable
from .ingest import coerce
from .profiling import _label_variants, iqr_bounds, semantic_type


def need(df: pd.DataFrame, column: str | None) -> str:
    if column is None or column not in df.columns:
        raise Unprocessable(f"There is no column called {column!r}.")
    return column


def _parse(s: pd.Series, value: Any) -> Any:
    try:
        if pd.api.types.is_datetime64_any_dtype(s):
            return pd.Timestamp(value)
        if pd.api.types.is_bool_dtype(s):
            return str(value).strip().lower() in ("true", "1", "yes")
        if pd.api.types.is_numeric_dtype(s):
            return float(value)
    except (TypeError, ValueError) as exc:
        raise Unprocessable(f"{value!r} isn't a valid value for {s.name}.") from exc
    return str(value)


def apply_filters(df: pd.DataFrame, filters: list[dict[str, Any]]) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for f in filters:
        s = df[need(df, f["column"])]
        op, value = f["op"], f.get("value")
        if op == "missing":
            m = s.isna()
        elif op == "present":
            m = s.notna()
        elif op == "contains":
            m = s.astype(str).str.contains(str(value), case=False, regex=False) & s.notna()
        elif op == "in":
            m = (
                s.astype(str).isin([str(v) for v in (value if isinstance(value, list) else [value])])
                & s.notna()
            )
        else:
            if op in ("gt", "gte", "lt", "lte") and semantic_type(s) not in (
                "numeric",
                "datetime",
                "id",
                "constant",
            ):
                raise Unprocessable(
                    f"{f['column']} isn't numeric or a date, so it can't be compared with {op}."
                )
            v = _parse(s, value)
            m = {"eq": s.eq, "ne": s.ne, "gt": s.gt, "gte": s.ge, "lt": s.lt, "lte": s.le}[op](v)
        mask &= m.fillna(False).astype(bool)
    return df[mask]


def apply_operation(df: pd.DataFrame, op: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    """Returns a new frame and a plain-language description of what changed."""
    kind = op["op"]
    before = len(df)
    df = df.copy()
    if kind == "drop_duplicates":
        df = df.drop_duplicates().reset_index(drop=True)
        return df, f"Removed {before - len(df):,} duplicate rows"
    if kind == "filter":
        df = apply_filters(df, op.get("filters") or []).reset_index(drop=True)
        return df, f"Kept {len(df):,} of {before:,} rows matching {len(op.get('filters') or [])} filter(s)"
    if kind == "derive":
        return _derive(df, op)

    col = need(df, op.get("column"))
    s = df[col]
    if kind == "drop_column":
        if df.shape[1] == 1:
            raise Unprocessable("A dataset needs at least one column.")
        return df.drop(columns=col), f"Dropped column {col}"
    if kind == "rename":
        new = str(op.get("name") or "").strip()[:80]
        if not new or new in df.columns:
            raise Unprocessable("Pick a new column name that isn't already used.")
        return df.rename(columns={col: new}), f"Renamed {col} to {new}"
    if kind == "drop_missing":
        df = df[s.notna()].reset_index(drop=True)
        return df, f"Removed {before - len(df):,} rows with no {col}"
    if kind == "fill_missing":
        strategy, k = op.get("strategy", "median"), int(s.isna().sum())
        if strategy in ("mean", "median"):
            if not pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
                raise Unprocessable(f"{col} isn't numeric, so it has no {strategy}.")
            value = getattr(s, strategy)()
            df[col] = s.astype(float).fillna(value)
            shown = f"{value:,.4g}"
        elif strategy == "mode":
            value = s.mode(dropna=True).iloc[0]
            df[col] = s.fillna(value)
            shown = str(value)
        else:
            value = _parse(s, op.get("value"))
            df[col] = s.fillna(value)
            shown = str(value)
        return df, f"Filled {k:,} missing values in {col} with {strategy} ({shown})"
    if kind == "clip_outliers":
        if semantic_type(s) != "numeric":
            raise Unprocessable(f"{col} isn't numeric.")
        k = float(op.get("k", 1.5))
        lo, hi = iqr_bounds(s.dropna().astype(float), k)
        hit = int(((s < lo) | (s > hi)).sum())
        df[col] = s.astype(float).clip(lo, hi)
        return df, f"Capped {hit:,} values in {col} to {lo:,.4g} – {hi:,.4g}"
    if kind == "normalize_labels":
        counts = s.dropna().astype(str).value_counts()
        mapping = {}
        for labels in _label_variants(s).values():
            keep = max(labels, key=lambda v: (counts[v], v.strip() == v))
            mapping.update({v: keep.strip() for v in labels if v != keep.strip()})
        hit = int(s.isin(list(mapping)).sum())
        df[col] = s.replace(mapping)
        return df, f"Merged {hit:,} variant labels in {col}"
    if kind == "cast":
        return _cast(df, col, str(op.get("to")))
    raise Unprocessable(f"Unknown operation {kind!r}.")


def _cast(df: pd.DataFrame, col: str, to: str) -> tuple[pd.DataFrame, str]:
    s = df[col]
    lost_before = s.isna().sum()
    if to == "text":
        df[col] = s.astype(object).map(lambda v: None if pd.isna(v) else str(v))
    elif to == "numeric":
        df[col] = pd.to_numeric(s.astype(object).where(s.notna(), None), errors="coerce").astype(float)
    elif to == "datetime":
        df[col] = pd.to_datetime(s, errors="coerce", format="mixed").astype("datetime64[us]")
    elif to == "auto":
        df[col] = coerce(s.astype(object))
    else:
        raise Unprocessable("Columns can be converted to text, numeric or datetime.")
    lost = int(df[col].isna().sum() - lost_before)
    if len(df) and df[col].isna().all():
        raise Unprocessable(f"None of the values in {col} can be read as {to}.")
    return df, f"Converted {col} to {to}" + (f" ({lost:,} values could not be converted)" if lost else "")


def _derive(df: pd.DataFrame, op: dict[str, Any]) -> tuple[pd.DataFrame, str]:
    name = str(op.get("name") or "").strip()[:80]
    if not name or name in df.columns:
        raise Unprocessable("Pick a name for the new column that isn't already used.")
    fn, a = op.get("fn"), need(df, op.get("column"))
    x = df[a]
    if fn in ("year", "month", "weekday", "is_weekend"):
        if not pd.api.types.is_datetime64_any_dtype(x):
            raise Unprocessable(f"{a} isn't a date column.")
        d = x.dt
        if fn == "is_weekend":
            df[name] = (d.dayofweek >= 5).astype("boolean").mask(x.isna())
        elif fn == "weekday":
            df[name] = d.day_name().astype(object)
        else:
            df[name] = getattr(d, fn).astype(float)
        return df, f"Added {name} = {fn}({a})"
    if not pd.api.types.is_numeric_dtype(x) or pd.api.types.is_bool_dtype(x):
        raise Unprocessable(f"{a} isn't numeric.")
    x = x.astype(float)
    if fn == "log1p":
        if (x <= -1).any():
            raise Unprocessable(f"{a} has values of -1 or below, so its log isn't defined.")
        df[name] = np.log1p(x)
        return df, f"Added {name} = log(1 + {a})"
    if fn == "quartile":
        df[name] = pd.qcut(x, 4, labels=False, duplicates="drop").map(
            lambda v: None if pd.isna(v) else f"Q{int(v) + 1}"
        )
        return df, f"Added {name} = quartile({a})"
    b = need(df, op.get("other"))
    if not pd.api.types.is_numeric_dtype(df[b]) or pd.api.types.is_bool_dtype(df[b]):
        raise Unprocessable(f"{b} isn't numeric.")
    y = df[b].astype(float)
    if fn not in ("add", "subtract", "multiply", "divide"):
        raise Unprocessable("Unknown formula.")
    res = {"add": x + y, "subtract": x - y, "multiply": x * y, "divide": x / y.replace(0, np.nan)}[fn]
    df[name] = res
    return df, f"Added {name} = {a} {dict(add='+', subtract='-', multiply='×', divide='÷')[fn]} {b}"
