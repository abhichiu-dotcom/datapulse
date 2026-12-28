"""Request bodies. Limits here are the first line of input validation."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Name = Annotated[str, Field(min_length=1, max_length=200)]
Scalar = str | float | int | bool | None


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Filter(Body):
    column: Name
    op: Literal["eq", "ne", "gt", "gte", "lt", "lte", "contains", "in", "missing", "present"]
    value: Scalar | list[Scalar] = None


class RowsQuery(Body):
    filters: list[Filter] = Field(default_factory=list, max_length=20)
    sort: Name | None = None
    descending: bool = False
    page: int = Field(1, ge=1, le=100_000)
    page_size: int = Field(50, ge=1, le=200)


class Operation(Body):
    op: Literal[
        "drop_duplicates",
        "drop_column",
        "rename",
        "drop_missing",
        "fill_missing",
        "clip_outliers",
        "normalize_labels",
        "cast",
        "filter",
        "derive",
    ]
    column: Name | None = None
    other: Name | None = None
    name: Name | None = None
    strategy: Literal["mean", "median", "mode", "value"] | None = None
    value: Scalar = None
    k: float | None = Field(None, ge=0.5, le=10)
    to: Literal["text", "numeric", "datetime", "auto"] | None = None
    fn: (
        Literal[
            "year",
            "month",
            "weekday",
            "is_weekend",
            "log1p",
            "quartile",
            "add",
            "subtract",
            "multiply",
            "divide",
        ]
        | None
    ) = None
    filters: list[Filter] | None = Field(None, max_length=20)


class OperationsBody(Body):
    operations: list[Operation] = Field(min_length=1, max_length=40)


class ChartSpec(Body):
    kind: Literal["histogram", "scatter", "box", "bar", "line"]
    x: Name
    y: Name | None = None
    color: Name | None = None
    agg: Literal["count", "mean", "median", "sum"] | None = None
    freq: Literal["D", "W", "MS"] | None = None
    bins: int | None = Field(None, ge=2, le=100)
    filters: list[Filter] = Field(default_factory=list, max_length=20)


class DemoBody(Body):
    key: Literal["retention", "bikes"]


class RenameBody(Body):
    name: Name


class VersionBody(Body):
    version: int = Field(ge=1)


class ModelChoice(Body):
    key: Name
    params: dict[str, float] = Field(default_factory=dict)


class ExperimentBody(Body):
    dataset_id: Name
    name: str | None = Field(None, max_length=200)
    task: Literal["regression", "classification", "clustering", "anomaly", "forecast"]
    # supervised
    target: Name | None = None
    features: list[Name] = Field(default_factory=list, max_length=200)
    models: list[ModelChoice] = Field(default_factory=list, max_length=6)
    test_size: float = Field(0.2, ge=0.1, le=0.4)
    cv_folds: int = Field(5, ge=3, le=10)
    seed: int = Field(42, ge=0, le=2**31 - 1)
    time_column: Name | None = None
    positive: str | None = Field(None, max_length=200)
    balance: bool = False
    tune: bool = False
    # clustering / anomaly
    k: int | None = Field(None, ge=2, le=8)
    contamination: float = Field(0.02, ge=0.001, le=0.2)
    # forecast
    date: Name | None = None
    value: Name | None = None
    freq: Literal["D", "W", "MS"] | None = None
    agg: Literal["mean", "sum"] = "mean"
    horizon: int = Field(30, ge=1, le=365)


class ExperimentPatch(Body):
    name: Name | None = None
    notes: str | None = Field(None, max_length=5000)


class PredictBody(Body):
    rows: list[dict[str, Any]] = Field(min_length=1, max_length=500)


class AskBody(Body):
    question: str = Field(min_length=2, max_length=1000)


class SettingsBody(Body):
    display_name: str | None = Field(None, max_length=80)
    role: str | None = Field(None, max_length=80)
    default_cv_folds: int | None = Field(None, ge=3, le=10)
    default_test_size: float | None = Field(None, ge=0.1, le=0.4)
    default_seed: int | None = Field(None, ge=0, le=2**31 - 1)
    use_llm: bool | None = None
    reduce_motion: bool | None = None
