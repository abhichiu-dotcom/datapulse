"""The model catalogue. The UI builds its hyperparameter forms from this."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ...errors import Unprocessable


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str  # int | float
    default: float
    min: float
    max: float
    help: str
    search: tuple = ()
    log: bool = False


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    tasks: tuple[str, ...]
    blurb: str
    build: Callable[[str, dict[str, Any], int, bool], Any]
    params: tuple[Param, ...] = field(default_factory=tuple)


def _weight(task: str, balance: bool) -> dict[str, Any]:
    return {"class_weight": "balanced"} if balance and task == "classification" else {}


def _linear(task, p, seed, balance):
    return Ridge(alpha=p["alpha"]) if p["alpha"] > 0 else LinearRegression()


def _logistic(task, p, seed, balance):
    return LogisticRegression(C=p["C"], max_iter=2000, **_weight(task, balance))


def _tree(task, p, seed, balance):
    cls = DecisionTreeClassifier if task == "classification" else DecisionTreeRegressor
    return cls(
        max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"],
        random_state=seed,
        **_weight(task, balance),
    )


def _forest(task, p, seed, balance):
    cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
    return cls(
        n_estimators=p["n_estimators"],
        max_depth=p["max_depth"],
        min_samples_leaf=p["min_samples_leaf"],
        max_features="sqrt" if task == "classification" else 0.5,
        random_state=seed,
        n_jobs=-1,
        **_weight(task, balance),
    )


def _boost(task, p, seed, balance):
    cls = HistGradientBoostingClassifier if task == "classification" else HistGradientBoostingRegressor
    return cls(
        max_iter=p["max_iter"],
        learning_rate=p["learning_rate"],
        max_leaf_nodes=p["max_leaf_nodes"],
        l2_regularization=p["l2"],
        early_stopping=False,
        random_state=seed,
        **_weight(task, balance),
    )


_DEPTH = Param(
    "max_depth",
    "Max depth",
    "int",
    6,
    1,
    30,
    "How many questions a tree may ask in a row. Deeper trees overfit more easily.",
    (3, 5, 8, 12),
)
_LEAF = Param(
    "min_samples_leaf",
    "Min rows per leaf",
    "int",
    10,
    1,
    200,
    "Higher values give smoother, more cautious trees.",
    (3, 10, 25, 50),
)

MODELS: dict[str, ModelSpec] = {
    m.key: m
    for m in (
        ModelSpec(
            "linear",
            "Linear regression",
            ("regression",),
            "A straight-line baseline that is easy to explain.",
            _linear,
            (
                Param(
                    "alpha",
                    "Ridge penalty",
                    "float",
                    0,
                    0,
                    1000,
                    "0 is ordinary least squares. Higher values shrink coefficients.",
                    (0.01, 0.1, 1, 10, 100),
                ),
            ),
        ),
        ModelSpec(
            "logistic",
            "Logistic regression",
            ("classification",),
            "Fast, well-calibrated and easy to explain.",
            _logistic,
            (
                Param(
                    "C",
                    "Inverse penalty (C)",
                    "float",
                    1,
                    0.001,
                    100,
                    "Lower values regularise more.",
                    (0.01, 0.1, 1, 10),
                    True,
                ),
            ),
        ),
        ModelSpec(
            "tree",
            "Decision tree",
            ("regression", "classification"),
            "One readable set of if-then rules.",
            _tree,
            (_DEPTH, _LEAF),
        ),
        ModelSpec(
            "forest",
            "Random forest",
            ("regression", "classification"),
            "Averages many varied trees. A strong default.",
            _forest,
            (
                Param(
                    "n_estimators",
                    "Trees",
                    "int",
                    200,
                    20,
                    600,
                    "More trees are steadier and slower.",
                    (100, 200, 300),
                ),
                Param(
                    "max_depth",
                    "Max depth",
                    "int",
                    12,
                    1,
                    40,
                    "Limits how detailed each tree gets.",
                    (6, 10, 16, 24),
                ),
                Param(
                    "min_samples_leaf",
                    "Min rows per leaf",
                    "int",
                    3,
                    1,
                    200,
                    "Higher values smooth the forest.",
                    (1, 3, 8, 20),
                ),
            ),
        ),
        ModelSpec(
            "boosting",
            "Gradient boosting",
            ("regression", "classification"),
            "Trees that each fix the last one's errors. Often the most accurate.",
            _boost,
            (
                Param(
                    "max_iter", "Rounds", "int", 150, 10, 800, "How many trees to add.", (60, 120, 200, 300)
                ),
                Param(
                    "learning_rate",
                    "Learning rate",
                    "float",
                    0.06,
                    0.005,
                    0.5,
                    "Smaller steps need more rounds.",
                    (0.02, 0.04, 0.08, 0.15),
                    True,
                ),
                Param(
                    "max_leaf_nodes", "Leaves per tree", "int", 15, 2, 127, "Size of each tree.", (7, 15, 31)
                ),
                Param("l2", "L2 penalty", "float", 1, 0, 100, "Shrinks leaf values.", (0, 1, 5, 20)),
            ),
        ),
    )
}


def resolve(key: str, task: str, given: dict[str, Any]) -> tuple[ModelSpec, dict[str, Any]]:
    spec = MODELS.get(key)
    if spec is None or task not in spec.tasks:
        raise Unprocessable(f"{key!r} can't be used for {task}.")
    unknown = set(given) - {p.key for p in spec.params}
    if unknown:
        raise Unprocessable(f"{spec.label} has no setting called {sorted(unknown)[0]!r}.")
    out = {}
    for p in spec.params:
        try:
            v = float(given.get(p.key, p.default))
        except (TypeError, ValueError) as exc:
            raise Unprocessable(f"{p.label} must be a number.") from exc
        if not p.min <= v <= p.max:
            raise Unprocessable(f"{p.label} must be between {p.min:g} and {p.max:g}.")
        out[p.key] = int(v) if p.kind == "int" else v
    return spec, out


def catalogue() -> list[dict[str, Any]]:
    return [
        {
            "key": m.key,
            "label": m.label,
            "tasks": m.tasks,
            "blurb": m.blurb,
            "params": [
                {k: getattr(p, k) for k in ("key", "label", "kind", "default", "min", "max", "help", "log")}
                for p in m.params
            ],
        }
        for m in MODELS.values()
    ]
