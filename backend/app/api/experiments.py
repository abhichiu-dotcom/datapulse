"""Experiments: train, compare, predict."""

from typing import Any

import sklearn
from fastapi import APIRouter
from sqlalchemy import func, select

from ..config import get_settings
from ..db import Dataset, Experiment, Run
from ..errors import AppError, NotFound, Unprocessable
from ..schemas import ExperimentBody, ExperimentPatch, PredictBody
from ..services import jobs, storage
from ..services.jsonsafe import clean
from ..services.ml import registry, supervised
from ..services.profiling import types_of
from .deps import Db, OwnExperiment, Ws, owned_dataset, version_of

router = APIRouter(tags=["experiments"])
SUPERVISED = ("regression", "classification")


def leader(e: Experiment) -> Run | None:
    return next((r for r in e.runs if r.model == e.summary.get("best")), None)


def headline(e: Experiment, r: Run | None) -> float | None:
    """The number shown in lists: hold-out score for supervised tasks, else the task's own metric."""
    if r is None:
        return None
    return (r.metrics.get("test") or r.metrics).get(e.summary["primary"])


def brief(e: Experiment, dataset_name: str) -> dict[str, Any]:
    top = leader(e)
    base = next((r for r in e.runs if r.model == "baseline"), None)
    return clean(
        {
            "id": e.id,
            "name": e.name,
            "notes": e.notes,
            "task": e.task,
            "status": e.status,
            "stage": e.stage,
            "progress": e.progress,
            "error": e.error,
            "dataset_id": e.dataset_id,
            "dataset_name": dataset_name,
            "dataset_version": e.dataset_version,
            "target": e.config.get("target") or e.config.get("value"),
            "created_at": e.created_at,
            "finished_at": e.finished_at,
            "kind": e.summary.get("kind"),
            "primary": e.summary.get("primary"),
            "higher_is_better": e.summary.get("higher_is_better"),
            "best": e.summary.get("best"),
            "score": headline(e, top),
            "baseline": headline(e, base),
            "runs": [
                {
                    "id": r.id,
                    "model": r.model,
                    "params": r.params,
                    "score": headline(e, r),
                    "cv": (r.metrics.get("cv") or {}).get(e.summary.get("primary")),
                    "metrics": r.metrics.get("test") or r.metrics,
                }
                for r in e.runs
            ],
        }
    )


def _name(db, e: Experiment) -> str:
    d = db.get(Dataset, e.dataset_id)
    return d.name if d else "Deleted dataset"


@router.get("/ml/models")
def models():
    return registry.catalogue()


@router.get("/experiments")
def list_experiments(db: Db, ws: Ws, dataset_id: str | None = None):
    q = (
        select(Experiment, Dataset.name)
        .join(Dataset, Dataset.id == Experiment.dataset_id)
        .where(Experiment.workspace_id == ws.id)
    )
    if dataset_id:
        q = q.where(Experiment.dataset_id == dataset_id)
    return [brief(e, n) for e, n in db.execute(q.order_by(Experiment.created_at.desc()).limit(200))]


@router.post("/experiments", status_code=202)
def create_experiment(body: ExperimentBody, db: Db, ws: Ws):
    d = owned_dataset(body.dataset_id, db, ws)
    active = db.scalar(
        select(func.count())
        .select_from(Experiment)
        .where(Experiment.workspace_id == ws.id, Experiment.status.in_(("queued", "running")))
    )
    if active >= get_settings().max_active_jobs_per_workspace:
        raise AppError(
            "Two experiments are already running. Wait for one to finish.", status=429, code="busy"
        )
    keep = {
        "supervised": (
            "target",
            "features",
            "models",
            "test_size",
            "cv_folds",
            "seed",
            "time_column",
            "positive",
            "balance",
            "tune",
        ),
        "clustering": ("features", "k", "seed"),
        "anomaly": ("features", "contamination", "seed"),
        "forecast": ("date", "value", "freq", "agg", "horizon"),
    }["supervised" if body.task in SUPERVISED else body.task]
    raw = body.model_dump()
    cfg = {k: raw[k] for k in keep}
    v = version_of(d)
    df = storage.load_frame(d.id, v.number)
    # Fail now, with a clear message, instead of inside the background job.
    if body.task in SUPERVISED:
        if not body.target or not body.models:
            raise Unprocessable("Pick a target and at least one model.")
        if len({m.key for m in body.models}) != len(body.models):
            raise Unprocessable("Each model can appear once per experiment.")
        for m in cfg["models"]:
            _, m["params"] = registry.resolve(m["key"], body.task, m["params"])
        supervised.Problem(df, cfg | {"task": body.task})
        cfg["task"] = body.task
        default = f"Predict {body.target}"
    elif body.task == "forecast":
        t = types_of(df)
        if t.get(body.date) != "datetime" or t.get(body.value) != "numeric":
            raise Unprocessable("Forecasting needs a date column and a numeric column.")
        default = f"Forecast {body.value}"
    else:
        if len(body.features) < 2:
            raise Unprocessable("Pick at least two features.")
        default = "Find groups" if body.task == "clustering" else "Find unusual rows"
    cfg["environment"] = {"scikit_learn": sklearn.__version__, "data_sha256": v.sha256}
    e = Experiment(
        workspace_id=ws.id,
        dataset_id=d.id,
        dataset_version=v.number,
        name=(body.name or "").strip() or default,
        task=body.task,
        config=cfg,
    )
    db.add(e)
    db.commit()
    jobs.submit(e.id)
    return brief(e, d.name)


@router.get("/experiments/{experiment_id}")
def get_experiment(e: OwnExperiment, db: Db):
    runs = [
        {
            "id": r.id,
            "model": r.model,
            "params": r.params,
            "metrics": r.metrics,
            "artifacts": r.artifacts,
            "fit_seconds": r.fit_seconds,
            "can_predict": bool(r.model_sha256) and e.task in SUPERVISED,
        }
        for r in e.runs
    ]
    return brief(e, _name(db, e)) | clean({"config": e.config, "summary": e.summary, "runs": runs})


@router.get("/experiments/{experiment_id}/status")
def get_status(e: OwnExperiment):
    return {"status": e.status, "stage": e.stage, "progress": e.progress, "error": e.error}


@router.patch("/experiments/{experiment_id}")
def patch_experiment(body: ExperimentPatch, e: OwnExperiment, db: Db):
    if body.name is not None:
        e.name = body.name.strip() or e.name
    if body.notes is not None:
        e.notes = body.notes
    db.commit()
    return brief(e, _name(db, e))


@router.delete("/experiments/{experiment_id}", status_code=204)
def delete_experiment(e: OwnExperiment, db: Db):
    """Deleting a running experiment also cancels it at its next progress step."""
    ids = [r.id for r in e.runs]
    db.delete(e)
    db.commit()
    for i in ids:
        storage.delete_model(i)


def _bundle(run_id: str, db: Db, ws: Ws) -> dict[str, Any]:
    r = db.get(Run, run_id)
    if (
        r is None
        or r.experiment.workspace_id != ws.id
        or not r.model_sha256
        or r.experiment.task not in SUPERVISED
    ):
        raise NotFound("That model doesn't exist or can't make predictions.")
    return storage.load_model(r.id, r.model_sha256)


@router.get("/runs/{run_id}/form")
def prediction_form(run_id: str, db: Db, ws: Ws):
    b = _bundle(run_id, db, ws)
    return {k: b[k] for k in ("fields", "task", "kind", "classes", "positive", "target")}


@router.post("/runs/{run_id}/predict")
def predict(run_id: str, body: PredictBody, db: Db, ws: Ws):
    return {"predictions": supervised.predict(_bundle(run_id, db, ws), body.rows)}
