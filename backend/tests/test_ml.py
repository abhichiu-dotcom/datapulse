import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as M

from app.errors import Unprocessable
from app.services import demo
from app.services.ml import forecast, supervised, unsupervised


def quiet(*_):
    pass


@pytest.fixture(scope="module")
def reg():
    g = np.random.default_rng(0)
    n = 600
    df = pd.DataFrame({"a": g.normal(50, 9, n), "b": g.normal(size=n), "k": g.choice(["x", "y", "z"], n)})
    df["t"] = 3 * df.a + 10 * (df.k == "x") + g.normal(0, 5, n)
    df.loc[:30, "a"] = np.nan
    return df


CFG = {
    "target": "t",
    "features": ["a", "b", "k"],
    "models": [{"key": "linear"}, {"key": "forest", "params": {"n_estimators": 40}}],
}


def test_preprocessing_learns_from_training_rows_only(reg):
    p = supervised.Problem(reg, CFG)
    runs, _ = supervised.run(reg, CFG, quiet)
    num = runs[1]["bundle"]["model"][0].named_transformers_["num"]
    train = p.X.iloc[p.train]["a"]
    assert num["fill"].statistics_[0] == pytest.approx(train.median())
    assert num["fill"].statistics_[0] != pytest.approx(p.X["a"].median(), abs=1e-9)
    assert num["scale"].mean_[0] == pytest.approx(train.fillna(train.median()).mean())


def test_holdout_values_cannot_change_the_model(reg):
    p = supervised.Problem(reg, CFG)
    poisoned = reg.copy()
    rows = p.X.index[p.test]
    poisoned.loc[rows, "a"] = poisoned.loc[rows, "a"].fillna(0) * 1000
    a, b = (supervised.run(d, CFG, quiet)[0][1]["bundle"]["model"][-1].coef_ for d in (reg, poisoned))
    np.testing.assert_allclose(a, b)


def test_random_labels_score_like_guessing():
    g = np.random.default_rng(5)
    df = pd.DataFrame({f"f{i}": g.normal(size=500) for i in range(30)} | {"y": g.choice(["no", "yes"], 500)})
    runs, s = supervised.run(
        df,
        {
            "target": "y",
            "features": [f"f{i}" for i in range(30)],
            "models": [{"key": "forest", "params": {"n_estimators": 60}}],
        },
        quiet,
    )
    assert abs(runs[1]["cv"]["roc_auc"]["mean"] - 0.5) < 0.08
    assert any("simple guessing" in w for w in s["warnings"])


def test_regression_metrics_and_interval_coverage(reg):
    runs, s = supervised.run(reg, CFG, quiet)
    p = supervised.Problem(reg, CFG)
    lin = runs[1]
    y, pred = p.y[p.test], lin["bundle"]["model"].predict(p.X.iloc[p.test])
    assert lin["test"]["rmse"] == pytest.approx(np.sqrt(np.mean((y - pred) ** 2)))
    assert lin["test"]["mae"] == pytest.approx(np.mean(np.abs(y - pred)))
    assert lin["test"]["r2"] == pytest.approx(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    assert 0.82 <= lin["artifacts"]["diagnostics"]["interval"]["holdout_coverage"] <= 0.97
    assert s["best"] == "linear" and lin["artifacts"]["importance"][0]["feature"] == "a"


def test_classification_artifacts_agree_with_each_other():
    df = demo.load("retention")
    cfg = {
        "target": "churned",
        "features": ["contract", "tenure_months", "support_tickets", "signup_date", "autopay"],
        "models": [{"key": "logistic"}, {"key": "tree"}],
    }
    runs, s = supervised.run(df, cfg, quiet)
    assert s["positive"] == "True" and runs[0]["test"]["roc_auc"] == 0.5
    r = runs[1]
    (tn, fp), (fn, tp) = r["artifacts"]["diagnostics"]["confusion"]["matrix"]
    assert r["test"]["precision"] == pytest.approx(tp / (tp + fp)) and r["test"]["recall"] == pytest.approx(
        tp / (tp + fn)
    )
    half = next(t for t in r["artifacts"]["diagnostics"]["thresholds"] if t["t"] == 0.5)
    assert abs(half["tp"] - tp) <= 1 and half["tp"] + half["fn"] == tp + fn
    roc = r["artifacts"]["diagnostics"]["roc"][0]
    assert M.auc([q["x"] for q in roc["points"]], [q["y"] for q in roc["points"]]) == pytest.approx(
        roc["auc"], abs=0.02
    )
    assert runs[2]["artifacts"]["rules"][0]["n"] == s["n_train"]


def test_time_ordered_split_trains_on_the_past():
    df = demo.load("bikes").sample(frac=1, random_state=0)
    p = supervised.Problem(
        df, {"target": "rentals", "features": ["temperature_c", "date"], "time_column": "date"}
    )
    assert p.X["date"].iloc[p.train].max() <= p.X["date"].iloc[p.test].min()


def test_multiclass(reg):
    df = reg.assign(c=pd.cut(reg["t"], [-1e9, 130, 170, 1e9], labels=["low", "mid", "high"]).astype(object))
    runs, s = supervised.run(
        df,
        {
            "target": "c",
            "features": ["a", "b", "k"],
            "models": [{"key": "boosting", "params": {"max_iter": 40}}],
            "tune": False,
        },
        quiet,
    )
    assert s["kind"] == "multiclass" and runs[1]["test"]["f1_macro"] > 0.6
    out = supervised.predict(runs[1]["bundle"], [{"a": 80, "b": 0, "k": "x"}])[0]
    assert out["prediction"] == "high" and sum(q["p"] for q in out["probabilities"]) == pytest.approx(1)


def test_tuning_runs_and_says_so(reg):
    runs, s = supervised.run(reg, CFG | {"models": [{"key": "tree"}], "tune": True}, quiet)
    assert runs[1]["tuned"] and any("tuned" in w for w in s["warnings"])


@pytest.mark.parametrize(
    "change, words",
    [
        ({"features": ["t", "a"]}, "target"),
        ({"features": []}, "at least one"),
        ({"models": [{"key": "logistic"}]}, "can't be used"),
        ({"models": [{"key": "forest", "params": {"max_depth": 999}}]}, "between"),
        ({"models": [{"key": "forest", "params": {"oops": 1}}]}, "no setting"),
    ],
)
def test_bad_configs_are_explained(reg, change, words):
    with pytest.raises(Unprocessable, match=words):
        supervised.run(reg, CFG | change, quiet)


def test_prediction_flags_extrapolation_and_unknown_labels(reg):
    b = supervised.run(reg, CFG, quiet)[0][1]["bundle"]
    r = supervised.predict(b, [{"a": 5000, "b": 0, "k": "new"}])[0]
    assert r["low"] < r["prediction"] < r["high"] and len(r["notes"]) == 2
    with pytest.raises(Unprocessable):
        supervised.predict(b, [{"a": "banana"}])


def test_leakage_is_flagged(reg):
    items = supervised.suggest_features(reg.assign(copy=reg["t"] * 2 + 1), "t")["items"]
    leak = next(i for i in items if i["feature"] == "copy")
    assert leak["leak_risk"] and not leak["suggested"]


def test_kmeans_finds_planted_groups():
    g = np.random.default_rng(0)
    df = pd.DataFrame(
        np.vstack([g.normal(c, 0.4, (80, 2)) for c in ((0, 0), (6, 6), (0, 6))]), columns=["x", "y"]
    )
    runs, _ = unsupervised.cluster(df, {"features": ["x", "y"]}, quiet)
    assert runs[0]["params"]["k"] == 3 and sorted(q["size"] for q in runs[0]["artifacts"]["groups"]) == [
        80,
        80,
        80,
    ]


def test_missing_values_do_not_form_their_own_group():
    df = demo.load("retention")
    cols = ["tenure_months", "weekly_hours", "logins_30d", "support_tickets", "satisfaction"]
    runs, s = unsupervised.cluster(df, {"features": cols}, quiet)
    assert all(t["value"] is not None for q in runs[0]["artifacts"]["groups"] for t in q["traits"])
    assert any("typical value" in w for w in s["warnings"])


def test_anomaly_detector_finds_planted_rows():
    g = np.random.default_rng(0)
    df = pd.DataFrame(g.normal(size=(400, 3)), columns=list("abc"))
    df.iloc[[7, 99]] = [[9, -9, 9], [-10, 10, -10]]
    runs, _ = unsupervised.anomalies(df, {"features": list("abc"), "contamination": 0.01}, quiet)
    assert {r["row"] for r in runs[0]["artifacts"]["rows"][:2]} == {7, 99}


def test_forecast_beats_naive_on_trend_plus_season():
    n = 400
    y = (
        100
        + 0.5 * np.arange(n)
        + 20 * np.sin(2 * np.pi * np.arange(n) / 7)
        + np.random.default_rng(0).normal(0, 3, n)
    )
    df = pd.DataFrame({"d": pd.date_range("2025-01-01", periods=n), "y": y})
    runs, s = forecast.run(df, {"date": "d", "value": "y", "horizon": 14}, quiet)
    m = {r["model"]: r["metrics"] for r in runs}
    assert s["best"] != "seasonal_naive" and m[s["best"]]["mase"] < m["seasonal_naive"]["mase"]
    assert 0.7 <= m[s["best"]]["coverage"] <= 1
    last = next(r for r in runs if r["model"] == s["best"])["artifacts"]["forecast"]
    assert len(last) == 14 and last[0]["t"] == "2026-02-05" and abs(last[-1]["y"] - (100 + 0.5 * 413)) < 30
