"""Background training. A small thread pool keeps the API responsive; state lives in the database
so any process can report progress. For more than one server, swap `submit` for a queue such as
Celery or RQ: `execute` takes only an experiment id."""

import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime

from sqlalchemy import update
from sqlalchemy.exc import IntegrityError

from ..config import get_settings
from ..db import Experiment, Run, SessionLocal
from ..errors import AppError
from . import storage
from .ml import forecast, supervised, unsupervised

log = logging.getLogger("datapulse.jobs")
_pool = ThreadPoolExecutor(max_workers=get_settings().training_workers, thread_name_prefix="train")
ENGINES = {
    "regression": supervised.run,
    "classification": supervised.run,
    "clustering": unsupervised.cluster,
    "anomaly": unsupervised.anomalies,
    "forecast": forecast.run,
}


class Cancelled(Exception):
    pass


def submit(experiment_id: str) -> None:
    _pool.submit(execute, experiment_id)


def recover_interrupted() -> None:
    with SessionLocal() as db:
        db.execute(
            update(Experiment)
            .where(Experiment.status.in_(("queued", "running")))
            .values(status="failed", error="The server restarted during training. Run it again.")
        )
        db.commit()


def execute(experiment_id: str) -> None:
    def progress(pct: int, stage: str) -> None:
        with SessionLocal() as s:
            hit = s.execute(
                update(Experiment)
                .where(Experiment.id == experiment_id, Experiment.status == "running")
                .values(progress=min(99, pct), stage=stage)
            )
            s.commit()
            if hit.rowcount == 0:
                raise Cancelled

    saved: list[str] = []
    try:
        with SessionLocal() as db:
            exp = db.get(Experiment, experiment_id)
            if exp is None or exp.status != "queued":
                return
            exp.status, exp.stage = "running", "Preparing the data"
            db.commit()
            df = storage.load_frame(exp.dataset_id, exp.dataset_version)
            task, cfg = exp.task, dict(exp.config)
        runs, summary = ENGINES[task](df, cfg, progress)
        progress(98, "Saving models")
        with SessionLocal() as db:
            exp = db.get(Experiment, experiment_id)
            if exp is None:
                raise Cancelled
            for i, r in enumerate(runs):
                metrics = r.get("metrics") or {k: r[k] for k in ("cv", "test", "train", "ci", "tuned")}
                row = Run(
                    position=i,
                    model=r["model"],
                    params=r["params"],
                    metrics=metrics,
                    artifacts=r["artifacts"],
                    fit_seconds=r.get("fit_seconds", 0),
                )
                exp.runs.append(row)
                db.flush()
                if r.get("bundle") and r["model"] != "baseline":
                    saved.append(row.id)
                    row.model_sha256 = storage.save_model(row.id, r["bundle"])
            exp.summary, exp.status, exp.progress, exp.stage = summary, "done", 100, "Finished"
            exp.finished_at = datetime.now(UTC)
            db.commit()
        return
    except (Cancelled, IntegrityError):
        for run_id in saved:
            storage.delete_model(run_id)
        return
    except AppError as exc:
        message = exc.message
    except Exception:
        log.exception("experiment %s failed", experiment_id)
        message = "Training stopped because of an unexpected error. Try fewer features or different settings."
    with SessionLocal() as db:
        db.execute(
            update(Experiment)
            .where(Experiment.id == experiment_id)
            .values(status="failed", error=message, finished_at=datetime.now(UTC))
        )
        db.commit()
