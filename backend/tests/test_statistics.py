"""Numbers are checked against independent calculations, not against the code's own output."""

import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from app.errors import Unprocessable
from app.services import eda, ingest, profiling, transform


def test_type_inference():
    df = ingest.tidy(
        pd.DataFrame(
            {
                "zip": ["02139", "10001", "60601"] * 10,
                "price": ["$1,200.50", "$90", "n/a"] * 10,
                "when": ["2026-01-05", "2026-02-11", ""] * 10,
                "ok": ["yes", "no", "yes"] * 10,
                "row_id": range(30),
                "kind": ["a", "b", "c"] * 10,
            }
        )
    )
    t = profiling.types_of(df)
    assert t == {
        "zip": "categorical",
        "price": "numeric",
        "when": "datetime",
        "ok": "boolean",
        "row_id": "id",
        "kind": "categorical",
    }
    assert df["price"].iloc[0] == 1200.5 and df["price"].isna().sum() == 10


def test_descriptive_statistics_match_scipy():
    x = np.random.default_rng(0).gamma(2, 3, 500)
    s = profiling.profile(pd.DataFrame({"x": x, "y": x[::-1]}))["columns"][0]["stats"]
    assert s["mean"] == pytest.approx(x.mean()) and s["std"] == pytest.approx(x.std(ddof=1))
    assert s["skew"] == pytest.approx(stats.skew(x, bias=False)) and sum(s["histogram"]["counts"]) == 500


def test_tukey_outliers():
    s = pd.Series([*range(1, 21), 100.0], name="v")
    assert profiling.outlier_mask(s).tolist() == [False] * 20 + [True]


def test_correlation_ignores_missing_pairwise_and_is_symmetric():
    g = np.random.default_rng(1)
    df = pd.DataFrame({"a": g.normal(size=200)})
    df["b"] = df["a"] * 2 + g.normal(size=200)
    df.loc[:20, "b"] = np.nan
    r = eda.correlations(df)
    ok = df.dropna()
    assert (
        r["pairs"][0]["r"] == pytest.approx(np.corrcoef(ok["a"], ok["b"])[0, 1]) and r["pairs"][0]["n"] == 179
    )
    assert r["matrix"][0][1] == r["matrix"][1][0]


def test_fdr_controls_false_discoveries_on_noise():
    g = np.random.default_rng(2)
    df = pd.DataFrame({f"n{i}": g.normal(size=300) for i in range(25)})
    r = eda.relationships(df)
    assert r["tested"] == 300
    assert r["significant"] <= 2  # an uncorrected 5% test would flag about 15


def test_association_tests_pick_the_right_method():
    g = np.random.default_rng(3)
    k = g.choice(["a", "b"], 400)
    df = pd.DataFrame(
        {"k": k, "m": np.where(g.random(400) < 0.9, k, "z"), "v": g.normal(size=400) + (k == "a")}
    )
    t = profiling.types_of(df)
    kw = eda.associate(df, "v", "k", t)
    assert kw["test"] == "Kruskal-Wallis"
    assert kw["p"] == pytest.approx(stats.kruskal(df.v[df.k == "a"], df.v[df.k == "b"]).pvalue)
    assert eda.associate(df, "k", "m", t)["effect"] > 0.8


def test_scatter_fit_matches_linregress():
    df = pd.DataFrame(
        {"x": np.arange(50.0), "y": np.arange(50.0) * 3 + np.random.default_rng(0).normal(size=50)}
    )
    f = eda.chart(df, {"kind": "scatter", "x": "x", "y": "y"})["fit"]
    ref = stats.linregress(df.x, df.y)
    assert f["slope"] == pytest.approx(ref.slope) and f["r2"] == pytest.approx(ref.rvalue**2)


@pytest.mark.parametrize(
    "spec",
    [
        {"kind": "histogram", "x": "v", "color": "k"},
        {"kind": "box", "x": "k", "y": "v"},
        {"kind": "bar", "x": "k"},
        {"kind": "bar", "x": "k", "y": "v", "agg": "mean", "color": "k2"},
        {"kind": "line", "x": "d", "y": "v", "agg": "sum", "color": "k"},
    ],
)
def test_charts_are_strict_json(spec):
    n = 200
    df = pd.DataFrame(
        {
            "v": np.arange(n, dtype=float),
            "k": ["a", "b"] * 100,
            "k2": ["x", "y", None, "z"] * 50,
            "d": pd.date_range("2025-01-01", periods=n),
        }
    )
    json.dumps(eda.chart(df, spec), allow_nan=False)


def test_cleaning_operations():
    df = pd.DataFrame(
        {"p": ["Basic", "BASIC", "basic ", "Pro", "Basic", "Basic"], "v": [1.0, np.nan, 3.0, 5.0, 1.0, 1.0]}
    )
    out, _ = transform.apply_operation(df, {"op": "normalize_labels", "column": "p"})
    assert set(out["p"]) == {"Basic", "Pro"} and set(df["p"]) != set(out["p"])  # original untouched
    out, _ = transform.apply_operation(df, {"op": "fill_missing", "column": "v", "strategy": "median"})
    assert out["v"].iloc[1] == 1.0
    assert len(transform.apply_operation(df, {"op": "drop_duplicates"})[0]) == 4
    with pytest.raises(Unprocessable):
        transform.apply_operation(df, {"op": "fill_missing", "column": "p", "strategy": "mean"})


def test_divide_by_zero_becomes_missing():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [0.0, 4.0]})
    out, _ = transform.apply_operation(
        df, {"op": "derive", "fn": "divide", "column": "a", "other": "b", "name": "r"}
    )
    assert np.isnan(out["r"][0]) and out["r"][1] == 0.5
