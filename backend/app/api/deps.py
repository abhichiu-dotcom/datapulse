"""Shared dependencies: workspace identity and ownership checks."""

import hashlib
from typing import Annotated

from fastapi import Cookie, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import Dataset, DatasetVersion, Experiment, Workspace, get_db
from ..errors import AppError, NotFound

COOKIE = "datapulse_session"
Db = Annotated[Session, Depends(get_db)]


def hash_token(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def find_workspace(db: Session, token: str | None) -> Workspace | None:
    return db.scalar(select(Workspace).where(Workspace.token_hash == hash_token(token))) if token else None


def current_workspace(db: Db, datapulse_session: Annotated[str | None, Cookie()] = None) -> Workspace:
    ws = find_workspace(db, datapulse_session)
    if ws is None:
        raise AppError(
            "Your session has ended. Reload the page to start a new one.", status=401, code="no_session"
        )
    return ws


Ws = Annotated[Workspace, Depends(current_workspace)]


def owned_dataset(dataset_id: str, db: Db, ws: Ws) -> Dataset:
    d = db.get(Dataset, dataset_id)
    if d is None or d.workspace_id != ws.id:  # same answer either way, so ids can't be probed
        raise NotFound("That dataset doesn't exist.")
    return d


def owned_experiment(experiment_id: str, db: Db, ws: Ws) -> Experiment:
    e = db.get(Experiment, experiment_id)
    if e is None or e.workspace_id != ws.id:
        raise NotFound("That experiment doesn't exist.")
    return e


OwnDataset = Annotated[Dataset, Depends(owned_dataset)]
OwnExperiment = Annotated[Experiment, Depends(owned_experiment)]


def version_of(d: Dataset, number: int | None = None) -> DatasetVersion:
    want = number or d.current_version
    v = next((v for v in d.versions if v.number == want), None)
    if v is None:
        raise NotFound("That version doesn't exist.")
    return v
