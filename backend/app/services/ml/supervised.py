"""Regression and classification experiments.

Protocol: split once -> cross-validate on the training part -> refit on the training part ->
score the untouched hold-out once. The saved model is exactly the model that was scored.
"""

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import metrics as M
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import (
    KFold,
    ParameterSampler,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ...errors import Unprocessable
from ..jsonsafe import clean
from ..profiling import types_of
from .preprocess import MODEL_TYPES, as_matrix, preprocessor
from .registry import MODELS, resolve

Progress = Callable[[int, str], None]
POSITIVE_WORDS = {"true", "yes", "y", "1", "1.0", "positive", "churned", "default", "fraud", "spam"}
INTERVAL = 0.90
PRIMARY = {"regression": ("rmse", False), "binary": ("roc_auc", True), "multiclass": ("f1_macro", True)}


def infer_task(df: pd.DataFrame, target: str, types: dict[str, str]) -> str:
    t = types.get(target)
    if t is None:
        raise Unprocessable(f"There is no column called {target!r}.")
    if t in ("boolean", "categorical"):
        return "classification"
    if t == "numeric":
        s = df[target].dropna()
        return "classification" if s.nunique() == 2 else "regression"
    raise Unprocessable(f"{target} is a {t} column, so it can't be predicted.")


class Problem:
    """Validated data plus one fixed split, shared by every model so comparisons are paired."""

    def __init__(self, df: pd.DataFrame, cfg: dict[str, Any]):
        self.types = types_of(df)
        self.target = cfg["target"]
        self.task = infer_task(df, self.target, self.types)
        if cfg.get("task") and cfg["task"] != self.task:
            raise Unprocessable(f"{self.target} suits {self.task}, not {cfg['task']}.")
        self.features = [f for f in dict.fromkeys(cfg["features"])]
        if self.target in self.features:
            raise Unprocessable("The target can't also be a feature. The model would just copy it.")
        for f in self.features:
            if f not in self.types:
                raise Unprocessable(f"There is no column called {f!r}.")
            if self.types[f] not in MODEL_TYPES:
                raise Unprocessable(
                    f"{f} is a {self.types[f]} column. Leave it out: models would memorise it, not learn from it."
                )
        if not self.features:
            raise Unprocessable("Pick at least one feature.")

        d = df[df[self.target].notna()]
        self.dropped = len(df) - len(d)
        self.time_column = cfg.get("time_column") or None
        if self.time_column:
            if self.types.get(self.time_column) != "datetime":
                raise Unprocessable("A time-ordered split needs a date column.")
            d = d[d[self.time_column].notna()].sort_values(self.time_column, kind="stable")
        if len(d) < 40:
            raise Unprocessable("Training needs at least 40 rows with a known target.")
        self.X = as_matrix(d, self.features, self.types)
        self.seed, self.folds = int(cfg.get("seed", 42)), int(cfg.get("cv_folds", 5))
        test_size = float(cfg.get("test_size", 0.2))

        self.classes: list[str] = []
        self.positive: str | None = None
        if self.task == "classification":
            label = d[self.target].map(
                lambda v: str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
            )
            counts = label.value_counts()
            if not 2 <= len(counts) <= 20:
                raise Unprocessable("Classification needs a target with 2 to 20 classes.")
            if counts.min() < self.folds + 2:
                raise Unprocessable(
                    f"Class {counts.idxmin()!r} has only {counts.min()} rows. Merge or remove it, or use fewer folds."
                )
            self.classes = sorted(counts.index)
            if len(self.classes) == 2:
                want = cfg.get("positive")
                self.positive = (
                    want
                    if want in self.classes
                    else next(
                        (c for c in self.classes if c.strip().lower() in POSITIVE_WORDS), counts.idxmin()
                    )
                )
                self.classes = [c for c in self.classes if c != self.positive] + [self.positive]
            self.y = label.map({c: i for i, c in enumerate(self.classes)}).to_numpy()
        else:
            self.y = d[self.target].astype(float).to_numpy()
        self.kind = (
            "regression"
            if self.task == "regression"
            else "binary"
            if len(self.classes) == 2
            else "multiclass"
        )

        idx = np.arange(len(d))
        if self.time_column:
            cut = int(round(len(d) * (1 - test_size)))
            self.train, self.test = idx[:cut], idx[cut:]
            self.cv = TimeSeriesSplit(self.folds)
            if self.task == "classification" and (
                len(np.unique(self.y[self.train])) < len(self.classes)
                or len(np.unique(self.y[self.test])) < 2
            ):
                raise Unprocessable(
                    "With a time-ordered split, some classes are missing from one side. Use a random split."
                )
        else:
            strat = self.y if self.task == "classification" else None
            self.train, self.test = train_test_split(
                idx, test_size=test_size, random_state=self.seed, stratify=strat
            )
            cls = StratifiedKFold if self.task == "classification" else KFold
            self.cv = cls(self.folds, shuffle=True, random_state=self.seed)

    @property
    def scorer(self) -> str:
        return {"regression": "neg_root_mean_squared_error", "binary": "roc_auc", "multiclass": "f1_macro"}[
            self.kind
        ]

    def pipeline(self, estimator: Any) -> Pipeline:
        return Pipeline([("prep", preprocessor(self.features, self.types)), ("model", estimator)])


def score(p: Problem, y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None) -> dict[str, float]:
    if p.task == "regression":
        return {
            "rmse": float(np.sqrt(M.mean_squared_error(y, pred))),
            "mae": M.mean_absolute_error(y, pred),
            "r2": M.r2_score(y, pred),
            "median_ae": M.median_absolute_error(y, pred),
        }
    out = {"accuracy": M.accuracy_score(y, pred), "balanced_accuracy": M.balanced_accuracy_score(y, pred)}
    labels = list(range(len(p.classes)))
    if p.kind == "binary":
        out |= {
            "precision": M.precision_score(y, pred, zero_division=0),
            "recall": M.recall_score(y, pred, zero_division=0),
            "f1": M.f1_score(y, pred, zero_division=0),
            "roc_auc": M.roc_auc_score(y, proba[:, 1]),
            "average_precision": M.average_precision_score(y, proba[:, 1]),
            "brier": M.brier_score_loss(y, proba[:, 1]),
        }
    else:
        kw = dict(average="macro", zero_division=0, labels=labels)
        out |= {
            "precision_macro": M.precision_score(y, pred, **kw),
            "recall_macro": M.recall_score(y, pred, **kw),
            "f1_macro": M.f1_score(y, pred, **kw),
        }
        if len(np.unique(y)) == len(labels):
            out["roc_auc_ovr"] = M.roc_auc_score(y, proba, multi_class="ovr", labels=labels)
    out["log_loss"] = M.log_loss(y, proba, labels=labels)
    return {k: float(v) for k, v in out.items()}


def _predict(p: Problem, model: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    if p.task == "regression":
        return model.predict(X), None
    proba = np.zeros((len(X), len(p.classes)))
    proba[:, model.classes_] = model.predict_proba(X)
    return proba.argmax(1), proba


def cross_validate(
    p: Problem, model: Pipeline, tick: Callable[[int], None]
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    X, y = p.X.iloc[p.train], p.y[p.train]
    folds, seen, resid = [], [], []
    for i, (tr, va) in enumerate(p.cv.split(X, y)):
        if p.task == "classification" and (len(np.unique(y[tr])) < 2 or len(np.unique(y[va])) < 2):
            raise Unprocessable(
                "A cross-validation fold ended up with one class. Use fewer folds or a random split."
            )
        m = clone(model).fit(X.iloc[tr], y[tr])
        pred, proba = _predict(p, m, X.iloc[va])
        folds.append(score(p, y[va], pred, proba) | {"_ratio": len(va) / len(tr)})
        if p.task == "regression":
            seen.append(va)
            resid.append(y[va] - pred)
        tick(i + 1)
    ratio = float(np.mean([f.pop("_ratio") for f in folds]))
    summary = {
        k: {
            "mean": np.mean([f[k] for f in folds]),
            "std": np.std([f[k] for f in folds], ddof=1),
            "folds": [f[k] for f in folds],
        }
        for k in folds[0]
        if all(k in f for f in folds)
    }
    summary["_ratio"] = ratio
    return (
        summary,
        (np.concatenate(resid) if resid else np.array([])),
        (np.concatenate(seen) if seen else np.array([])),
    )


def conformal_quantile(abs_resid: np.ndarray, level: float = INTERVAL) -> float:
    """Finite-sample corrected quantile of out-of-fold absolute errors."""
    n = len(abs_resid)
    return float(np.quantile(abs_resid, min(1.0, np.ceil((n + 1) * level) / n), method="higher"))


def bootstrap_ci(
    p: Problem, y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None, reps: int = 400
) -> list[float] | None:
    rng = np.random.default_rng(p.seed)
    vals = []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if p.kind == "regression":
            vals.append(np.sqrt(np.mean((y[i] - pred[i]) ** 2)))
        elif len(np.unique(y[i])) < 2:
            continue
        elif p.kind == "binary":
            vals.append(M.roc_auc_score(y[i], proba[i, 1]))
        else:
            vals.append(M.f1_score(y[i], pred[i], average="macro", zero_division=0))
    return np.percentile(vals, [2.5, 97.5]).tolist() if len(vals) > 50 else None


def diagnostics(
    p: Problem, y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None, q: float | None
) -> dict[str, Any]:
    if p.task == "regression":
        rng = np.random.default_rng(p.seed)
        keep = np.sort(rng.choice(len(y), min(600, len(y)), replace=False))
        counts, edges = np.histogram(y - pred, bins=30)
        return {
            "actual_vs_predicted": [{"actual": y[i], "predicted": pred[i]} for i in keep],
            "residuals": {"counts": counts, "edges": edges},
            "interval": {
                "level": INTERVAL,
                "half_width": q,
                "holdout_coverage": float(np.mean(np.abs(y - pred) <= q)),
            },
        }
    n = len(p.classes)
    out: dict[str, Any] = {
        "confusion": {"labels": p.classes, "matrix": M.confusion_matrix(y, pred, labels=range(n))}
    }
    if p.kind == "binary":
        s = proba[:, 1]
        fpr, tpr, _ = M.roc_curve(y, s)
        prec, rec, _ = M.precision_recall_curve(y, s)

        def thin(a: np.ndarray, b: np.ndarray) -> list[dict]:
            i = np.unique(np.linspace(0, len(a) - 1, 120).astype(int))
            return [{"x": u, "y": v} for u, v in zip(a[i], b[i], strict=True)]

        out["roc"] = [{"label": p.positive, "auc": M.roc_auc_score(y, s), "points": thin(fpr, tpr)}]
        out["pr"] = {"points": thin(rec[::-1], prec[::-1]), "prevalence": float(np.mean(y))}
        frac, mean = calibration_curve(y, s, n_bins=8, strategy="quantile")
        out["calibration"] = [{"predicted": a, "observed": b} for a, b in zip(mean, frac, strict=True)]
        out["thresholds"] = [
            {
                "t": t,
                "tp": int(((s >= t) & (y == 1)).sum()),
                "fp": int(((s >= t) & (y == 0)).sum()),
                "fn": int(((s < t) & (y == 1)).sum()),
                "tn": int(((s < t) & (y == 0)).sum()),
            }
            for t in np.round(np.linspace(0.01, 0.99, 99), 2)
        ]
    else:
        out["roc"] = []
        for k, name in enumerate(p.classes[:5]):
            if 0 < (y == k).sum() < len(y):
                fpr, tpr, _ = M.roc_curve(y == k, proba[:, k])
                i = np.unique(np.linspace(0, len(fpr) - 1, 100).astype(int))
                out["roc"].append(
                    {
                        "label": name,
                        "auc": M.roc_auc_score(y == k, proba[:, k]),
                        "points": [{"x": a, "y": b} for a, b in zip(fpr[i], tpr[i], strict=True)],
                    }
                )
    return out


def effects(p: Problem, model: Pipeline, names: list[str]) -> list[dict[str, Any]]:
    """Partial dependence: average prediction as one feature is moved, others left as they are."""
    if p.kind == "multiclass":
        return []
    X = p.X.iloc[p.train]
    X = X.sample(min(250, len(X)), random_state=p.seed)
    out = []
    for f in names:
        if p.types[f] == "numeric":
            v = p.X.iloc[p.train][f].dropna()
            grid = np.unique(v.quantile(np.linspace(0.02, 0.98, 14)).to_numpy())
        elif p.types[f] in ("categorical", "boolean"):
            grid = p.X.iloc[p.train][f].dropna().value_counts().index[:8].to_numpy()
        else:
            continue
        pts = []
        for g in grid:
            Z = X.copy()
            Z[f] = g
            pred, proba = _predict(p, model, Z)
            pts.append({"x": g, "y": float((proba[:, 1] if p.kind == "binary" else pred).mean())})
        out.append({"feature": f, "type": p.types[f], "points": pts})
    return out


def tune(p: Problem, key: str, start: dict[str, Any], balance: bool, n_iter: int = 10) -> dict[str, Any]:
    """Random search with 3 inner folds, on training rows only."""
    spec = MODELS[key]
    space = {q.key: list(q.search) for q in spec.params if q.search}
    size = int(np.prod([len(v) for v in space.values()]))
    X, y = p.X.iloc[p.train], p.y[p.train]
    inner = (
        TimeSeriesSplit(3)
        if p.time_column
        else (StratifiedKFold if p.task == "classification" else KFold)(3, shuffle=True, random_state=p.seed)
    )
    best, best_score = start, -np.inf
    for cand in [start, *ParameterSampler(space, min(n_iter, size), random_state=p.seed)]:
        s = cross_val_score(
            p.pipeline(spec.build(p.task, cand, p.seed, balance)), X, y, cv=inner, scoring=p.scorer
        ).mean()
        if s > best_score:
            best, best_score = cand, s
    return dict(best)


def compare(runs: list[dict[str, Any]], primary: str, higher: bool) -> list[dict[str, Any]]:
    """Corrected resampled t-test (Nadeau & Bengio, 2003) of the leader against each other model.

    CV folds share training rows, so a plain t-test is overconfident; the extra ratio term fixes that.
    """
    real = [r for r in runs if r["model"] != "baseline"]
    if len(real) < 2:
        return []
    real.sort(key=lambda r: r["cv"][primary]["mean"], reverse=higher)
    top, out = real[0], []
    for other in real[1:]:
        diff, pval = _corrected_t(top, other, primary)
        out.append(
            {
                "leader": top["model"],
                "other": other["model"],
                "difference": diff,
                "p": pval,
                "clear": pval < 0.05,
            }
        )
    return clean(out)


def _corrected_t(a: dict[str, Any], b: dict[str, Any], primary: str) -> tuple[float, float]:
    d = np.array(a["cv"][primary]["folds"]) - np.array(b["cv"][primary]["folds"])
    se = np.sqrt(d.var(ddof=1) * (1 / len(d) + a["cv_ratio"]))
    return float(d.mean()), float(2 * stats.t.sf(abs(d.mean() / se), len(d) - 1)) if se > 0 else 1.0


def _beats(a: dict[str, Any], base: dict[str, Any], primary: str, higher: bool) -> bool:
    diff, pval = _corrected_t(a, base, primary)
    return (diff > 0) == higher and pval < 0.05


def run(
    df: pd.DataFrame, cfg: dict[str, Any], progress: Progress
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    p = Problem(df, cfg)
    primary, higher = PRIMARY[p.kind]
    X_tr, y_tr, X_te, y_te = p.X.iloc[p.train], p.y[p.train], p.X.iloc[p.test], p.y[p.test]
    dummy = DummyRegressor() if p.task == "regression" else DummyClassifier(strategy="prior")
    jobs: list[tuple[str, dict[str, Any], Any]] = [("baseline", {}, lambda _: dummy)]
    for m in cfg["models"]:
        spec, params = resolve(m["key"], p.task, m.get("params") or {})
        jobs.append((m["key"], params, spec))

    runs = []
    total = len(jobs) * (p.folds + 3)
    done = 0
    for key, params, spec in jobs:
        label = "Baseline" if key == "baseline" else spec.label
        began = time.perf_counter()
        tuned = False
        if key != "baseline" and cfg.get("tune"):
            progress(int(100 * done / total), f"{label}: searching settings")
            best = tune(p, key, params, bool(cfg.get("balance")))
            tuned, params = True, params | best
        est = dummy if key == "baseline" else spec.build(p.task, params, p.seed, bool(cfg.get("balance")))
        model = p.pipeline(est)
        cv, resid, _ = cross_validate(
            p,
            model,
            lambda i, d=done, lb=label: progress(int(100 * (d + i) / total), f"{lb}: fold {i} of {p.folds}"),
        )
        done += p.folds
        progress(int(100 * done / total), f"{label}: scoring the hold-out")
        t0 = time.perf_counter()
        model.fit(X_tr, y_tr)
        fit_seconds = time.perf_counter() - t0
        pred, proba = _predict(p, model, X_te)
        q = conformal_quantile(np.abs(resid)) if p.task == "regression" else None
        imp, pdp = [], []
        if key != "baseline":
            sub = np.random.default_rng(p.seed).choice(len(X_te), min(1500, len(X_te)), replace=False)
            if p.task == "classification" and len(np.unique(y_te[sub])) < 2:
                sub = np.arange(len(X_te))
            r = permutation_importance(
                model, X_te.iloc[sub], y_te[sub], scoring=p.scorer, n_repeats=6, random_state=p.seed
            )
            imp = sorted(
                (
                    {"feature": f, "importance": m, "std": s}
                    for f, m, s in zip(p.features, r.importances_mean, r.importances_std, strict=True)
                ),
                key=lambda d: -d["importance"],
            )
            pdp = effects(p, model, [i["feature"] for i in imp[:4]])
        ratio = cv.pop("_ratio")
        artifacts = {"diagnostics": diagnostics(p, y_te, pred, proba, q), "importance": imp, "effects": pdp}
        if key == "tree" and model[-1].get_n_leaves() <= 400:
            artifacts["rules"] = _rules(p, model)
        done += 3
        test = score(p, y_te, pred, proba)
        runs.append(
            {
                "model": key,
                "params": params,
                "tuned": tuned,
                "cv": clean(cv),
                "cv_ratio": ratio,
                "test": clean(test),
                "train": clean(score(p, y_tr, *_predict(p, model, X_tr))),
                "ci": clean(bootstrap_ci(p, y_te, pred, proba)),
                "artifacts": clean(artifacts),
                "fit_seconds": fit_seconds,
                "total_seconds": time.perf_counter() - began,
                "bundle": _bundle(p, model, q),
            }
        )
    # The leader is picked on CV, not the hold-out: choosing on the hold-out would bias its score.
    ranked = sorted(
        (r for r in runs if r["model"] != "baseline"), key=lambda r: r["cv"][primary]["mean"], reverse=higher
    )
    summary = {
        "kind": p.kind,
        "primary": primary,
        "higher_is_better": higher,
        "best": ranked[0]["model"],
        "classes": p.classes,
        "positive": p.positive,
        "n_train": len(p.train),
        "n_test": len(p.test),
        "rows_without_target": p.dropped,
        "comparison": compare(runs, primary, higher),
        "warnings": _warnings(p, runs, ranked[0], primary, higher),
    }
    return runs, clean(summary)


def _rules(p: Problem, model: Pipeline) -> list[dict[str, Any]]:
    """The top of a fitted tree, flattened. Numeric cut-offs are converted back to original units."""
    tree, names = model[-1].tree_, [str(n) for n in model[0].get_feature_names_out()]
    scale: dict[str, tuple[float, float]] = {}
    for part in ("num", "date"):
        if part in model[0].named_transformers_:
            t = model[0].named_transformers_[part]
            scale |= dict(
                zip(
                    t.get_feature_names_out(),
                    zip(t["scale"].mean_, t["scale"].scale_, strict=True),
                    strict=True,
                )
            )

    def question(name: str, cut: float) -> tuple[str, bool]:
        """Readable test, and whether the left branch (value <= cut) means yes."""
        mean, sd = scale.get(name, (0.0, 1.0))
        cut = cut * sd + mean
        if name.startswith("missingindicator_"):
            return f"{name.removeprefix('missingindicator_')} is missing", False
        for f in p.features:
            if name == f:
                return f"{f} is at most {cut:,.4g}", True
            if p.types[f] == "datetime" and name == f"{f}_days":
                return (
                    f"{f} is on or before {(pd.Timestamp('2000-01-01') + pd.Timedelta(days=int(cut))).date()}",
                    True,
                )
            if p.types[f] == "datetime" and name == f"{f}_weekend":
                return f"{f} is a weekend", False
            if p.types[f] == "datetime" and name.startswith(f"{f}_"):
                return f"{f} {name.removeprefix(f + '_').replace('_', ' ')} is at most {cut:.2f}", True
            if p.types[f] in ("categorical", "boolean") and name.startswith(f"{f}_"):
                value = name.removeprefix(f"{f}_")
                return f"{f} is {'a rare value' if value == 'infrequent_sklearn' else value}", False
        return name, False

    out = []

    def walk(i: int, depth: int, parent: int | None, side: str) -> None:
        leaf = tree.children_left[i] == -1 or depth == 3
        node: dict[str, Any] = {
            "id": i,
            "parent": parent,
            "side": side,
            "depth": depth,
            "n": int(tree.n_node_samples[i]),
        }
        v = tree.value[i][0]
        node["value"] = (
            float(v[0])
            if p.task == "regression"
            else float(v[1] / v.sum())
            if p.kind == "binary"
            else p.classes[int(v.argmax())]
        )
        if not leaf:
            node["question"], node["yes_left"] = question(names[tree.feature[i]], float(tree.threshold[i]))
        out.append(node)
        if not leaf:
            left = "Yes" if node["yes_left"] else "No"
            walk(tree.children_left[i], depth + 1, i, left)
            walk(tree.children_right[i], depth + 1, i, "No" if left == "Yes" else "Yes")

    walk(0, 0, None, "")
    return out


def _warnings(p: Problem, runs: list[dict], best: dict, primary: str, higher: bool) -> list[str]:
    out = []
    base = next(r for r in runs if r["model"] == "baseline")
    label = MODELS[best["model"]].label
    if not _beats(best, base, primary, higher):
        out.append("No model clearly beats simple guessing. These features may not carry the answer.")
    if p.kind == "binary":
        rate = float(np.mean(p.y))
        if min(rate, 1 - rate) < 0.2:
            out.append(
                f"Classes are uneven ({min(rate, 1 - rate):.0%} in the smaller one), so accuracy looks flattering. Use ROC AUC, precision and recall."
            )
        if best["test"]["roc_auc"] > 0.985:
            out.append(
                "The score is suspiciously high. Check whether a feature is only known after the outcome (target leakage)."
            )
    if p.kind == "regression" and best["test"]["r2"] > 0.995:
        out.append("The fit is suspiciously good. Check whether a feature is computed from the target.")
    key = "r2" if p.kind == "regression" else primary
    gap = best["train"][key] - best["test"][key]
    if gap > 0.12:
        out.append(
            f"{label} does much better on training data than on new data ({best['train'][key]:.2f} against {best['test'][key]:.2f}), a sign of overfitting."
        )
    if any(r["tuned"] for r in runs):
        out.append(
            "Settings were tuned on the same training rows used for cross-validation, so CV scores are slightly optimistic. The hold-out score is not affected."
        )
    if p.dropped:
        out.append(f"{p.dropped:,} rows had no {p.target} and were left out.")
    return out


def _bundle(p: Problem, model: Pipeline, q: float | None) -> dict[str, Any]:
    fields = []
    X = p.X.iloc[p.train]
    for f in p.features:
        s, t = X[f].dropna(), p.types[f]
        d: dict[str, Any] = {"name": f, "type": t}
        if t == "numeric":
            d |= {
                "min": s.min(),
                "max": s.max(),
                "default": float(f"{s.median():.6g}"),
                "integer": bool((s % 1 == 0).all()),
            }
        elif t == "datetime":
            d |= {"min": s.min(), "max": s.max(), "default": s.sort_values().iloc[len(s) // 2]}
        else:
            vc = s.value_counts()
            d |= {"options": vc.index[:50].tolist(), "default": vc.index[0]}
        fields.append(clean(d))
    return {
        "model": model,
        "task": p.task,
        "kind": p.kind,
        "types": {f: p.types[f] for f in p.features},
        "features": p.features,
        "classes": p.classes,
        "positive": p.positive,
        "half_width": q,
        "fields": fields,
        "target": p.target,
    }


def predict(bundle: dict[str, Any], rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    model, fields = bundle["model"], {f["name"]: f for f in bundle["fields"]}
    for r in rows:
        unknown = set(r) - set(fields)
        if unknown:
            raise Unprocessable(f"This model doesn't use a column called {sorted(unknown)[0]!r}.")
    frame = pd.DataFrame([{f: r.get(f) for f in bundle["features"]} for r in rows])
    X = as_matrix(frame, bundle["features"], bundle["types"])
    for f, t in bundle["types"].items():
        bad = X[f].isna() & frame[f].notna() & (frame[f].astype(str).str.strip() != "")
        if t in ("numeric", "datetime") and bad.any():
            raise Unprocessable(f"{frame.loc[bad, f].iloc[0]!r} isn't a valid value for {f}.")

    def out(Z: pd.DataFrame) -> np.ndarray:
        if bundle["task"] == "regression":
            return model.predict(Z)
        pr = np.zeros((len(Z), len(bundle["classes"])))
        pr[:, model.classes_] = model.predict_proba(Z)
        return pr

    res = out(X)
    results = []
    for i, _row in enumerate(rows):
        notes = []
        for f, d in fields.items():
            v = X.iloc[i][f]
            if pd.isna(v):
                notes.append(f"{f} is blank, so the model used its fill-in value.")
            elif d["type"] == "numeric" and not d["min"] <= v <= d["max"]:
                notes.append(f"{f} = {v:g} is outside the training range ({d['min']:g} to {d['max']:g}).")
            elif d["type"] in ("categorical", "boolean") and len(d["options"]) < 50 and v not in d["options"]:
                notes.append(f"The model never saw {f} = {v}.")
        r: dict[str, Any] = {"notes": notes}
        if bundle["task"] == "regression":
            v = float(res[i])
            r |= {
                "prediction": v,
                "low": v - bundle["half_width"],
                "high": v + bundle["half_width"],
                "level": INTERVAL,
            }
        else:
            k = int(res[i].argmax())
            r |= {
                "prediction": bundle["classes"][k],
                "probabilities": [
                    {"label": c, "p": q} for c, q in zip(bundle["classes"], res[i], strict=True)
                ],
            }
        if len(rows) == 1 and bundle["kind"] != "multiclass":
            swaps = pd.concat([X] * len(fields), ignore_index=True)
            for j, (f, d) in enumerate(fields.items()):
                default = pd.Timestamp(d["default"]) if d["type"] == "datetime" else d["default"]
                swaps.loc[j, f] = default
            alt = out(swaps)
            here = float(res[0]) if bundle["task"] == "regression" else float(res[0, 1])
            alt = alt if bundle["task"] == "regression" else alt[:, 1]
            r["contributions"] = sorted(
                (
                    {"feature": f, "typical": d["default"], "effect": here - float(a)}
                    for (f, d), a in zip(fields.items(), alt, strict=True)
                ),
                key=lambda c: -abs(c["effect"]),
            )
        results.append(r)
    return clean(results)


def suggest_features(df: pd.DataFrame, target: str, seed: int = 42, test_size: float = 0.2) -> dict[str, Any]:
    """Rank candidate features by mutual information on the *training* rows, and flag leakage."""
    types = types_of(df)
    task = infer_task(df, target, types)
    candidates = [c for c, t in types.items() if t in MODEL_TYPES and c != target]
    skipped = [
        {
            "feature": c,
            "reason": {"id": "Looks like an identifier", "text": "Free text", "constant": "Only one value"}[
                t
            ],
        }
        for c, t in types.items()
        if t not in MODEL_TYPES and c != target
    ]
    if not candidates:
        raise Unprocessable("There are no usable feature columns.")
    p = Problem(
        df, {"target": target, "features": candidates, "seed": seed, "test_size": test_size, "cv_folds": 3}
    )
    X, y = p.X.iloc[p.train], p.y[p.train]
    if len(X) > 5000:
        pick = np.random.default_rng(seed).choice(len(X), 5000, replace=False)
        X, y = X.iloc[pick], y[pick]
    items = []
    for f in candidates:
        t = types[f]
        if t == "numeric":
            v = X[[f]].fillna(X[f].median())
            discrete = False
        elif t == "datetime":
            v = pd.DataFrame(
                {f: (X[f].fillna(X[f].median()) - pd.Timestamp("2000-01-01")).dt.days.astype(float)}
            )
            discrete = False
        else:
            v = pd.DataFrame({f: pd.factorize(X[f].fillna("(missing)"))[0]})
            discrete = True
        mi = (mutual_info_regression if task == "regression" else mutual_info_classif)(
            v, y, discrete_features=[discrete], random_state=seed
        )[0]
        one = p.pipeline(None).set_params(
            prep=preprocessor([f], types),
            model=(DecisionTreeRegressor if task == "regression" else DecisionTreeClassifier)(
                max_depth=4, min_samples_leaf=10, random_state=seed
            ),
        )
        alone = float(
            cross_val_score(one, X[[f]], y, cv=3, scoring="r2" if task == "regression" else p.scorer).mean()
        )
        copy = task == "regression" and t == "numeric" and abs(stats.spearmanr(v[f], y).statistic) > 0.995
        leak = bool(copy or alone > (0.98 if task == "regression" else 0.985))
        items.append(
            {"feature": f, "type": t, "mutual_information": float(mi), "alone": alone, "leak_risk": leak}
        )
    top = max(i["mutual_information"] for i in items) or 1
    corr = X[[c for c in candidates if types[c] == "numeric"]].corr(method="spearman").abs()
    items.sort(key=lambda i: -i["mutual_information"])
    kept: list[str] = []
    for i in items:
        twin = next(
            (k for k in kept if k in corr and i["feature"] in corr and corr.loc[k, i["feature"]] > 0.95), None
        )
        i["relevance"] = i["mutual_information"] / top
        if i["leak_risk"]:
            i["suggested"], i["reason"] = (
                False,
                "Predicts the target almost perfectly by itself. Possible leakage.",
            )
        elif twin:
            i["suggested"], i["reason"] = False, f"Nearly the same as {twin}"
        elif i["relevance"] < 0.02:
            i["suggested"], i["reason"] = False, "Little sign of a link with the target"
        else:
            i["suggested"], i["reason"] = True, "Carries information about the target"
            kept.append(i["feature"])
    if not kept:
        items[0]["suggested"] = True
    return clean(
        {
            "task": task,
            "kind": p.kind,
            "classes": p.classes,
            "positive": p.positive,
            "items": items,
            "skipped": skipped,
            "alone_metric": "R²" if task == "regression" else "ROC AUC" if p.kind == "binary" else "macro F1",
        }
    )
