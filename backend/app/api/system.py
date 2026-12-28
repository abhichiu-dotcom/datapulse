"""Session, settings, dashboard summary and health."""

import secrets
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Cookie, Response
from sqlalchemy import func, select, text

from ..config import get_settings
from ..db import Dataset, Experiment, Run, Workspace
from ..schemas import SettingsBody
from ..services import demo
from ..services.eda import relationships
from ..services.profiling import profile
from . import datasets, experiments
from .deps import COOKIE, Db, Ws, find_workspace, hash_token

router = APIRouter(tags=["system"])
DEFAULTS = {
    "display_name": "",
    "role": "",
    "default_cv_folds": 5,
    "default_test_size": 0.2,
    "default_seed": 42,
    "use_llm": True,
    "reduce_motion": False,
}


@router.get("/health")
def health(db: Db):
    db.execute(text("select 1"))
    return {"status": "ok"}


def _settings(ws: Workspace) -> dict:
    s = get_settings()
    return {
        "settings": DEFAULTS | ws.settings,
        "llm": {
            "configured": s.llm_enabled,
            "provider": s.llm_provider if s.llm_enabled else None,
            "model": s.llm_model if s.llm_enabled else None,
        },
        "limits": {"max_upload_mb": s.max_upload_mb, "max_rows": s.max_rows, "max_columns": s.max_columns},
        "created_at": ws.created_at,
    }


@router.post("/session")
def session(response: Response, db: Db, datapulse_session: Annotated[str | None, Cookie()] = None):
    ws = find_workspace(db, datapulse_session)
    if ws is None:
        token = secrets.token_urlsafe(32)
        ws = Workspace(token_hash=hash_token(token), settings={})
        db.add(ws)
        db.commit()
        response.set_cookie(
            COOKIE,
            token,
            max_age=60 * 60 * 24 * 180,
            httponly=True,
            samesite="lax",
            secure=get_settings().cookie_secure,
        )
    return _settings(ws)


@router.put("/settings")
def put_settings(body: SettingsBody, db: Db, ws: Ws):
    ws.settings = ws.settings | body.model_dump(exclude_none=True)
    db.commit()
    return _settings(ws)


@router.get("/overview")
def overview(db: Db, ws: Ws):
    data = list(
        db.scalars(select(Dataset).where(Dataset.workspace_id == ws.id).order_by(Dataset.created_at.desc()))
    )
    exps = [
        experiments.brief(e, n)
        for e, n in db.execute(
            select(Experiment, Dataset.name)
            .join(Dataset, Dataset.id == Experiment.dataset_id)
            .where(Experiment.workspace_id == ws.id)
            .order_by(Experiment.created_at.desc())
            .limit(50)
        )
    ]
    models = db.scalar(
        select(func.count())
        .select_from(Run)
        .join(Experiment)
        .where(Experiment.workspace_id == ws.id, Run.model != "baseline")
    )
    shown = [datasets.brief(d) for d in data]
    return {
        "datasets": shown,
        "experiments": exps[:8],
        "totals": {
            "datasets": len(shown),
            "rows": sum(d["rows"] for d in shown),
            "experiments": len(exps),
            "models": models,
            "quality": round(sum(d["quality"] for d in shown) / len(shown)) if shown else None,
        },
    }


@lru_cache
def _showcase() -> dict:
    df = demo.load("retention")
    p = profile(df)
    r = relationships(df)
    return {
        "name": demo.DEMOS["retention"]["name"],
        "rows": p["rows"],
        "columns": p["columns"],
        "quality": p["quality"],
        "tested": r["tested"],
        "significant": r["significant"],
        "relationships": [
            {k: i[k] for k in ("a", "b", "effect", "strength", "test")} for i in r["items"][:5]
        ],
        "recommendations": [
            {"title": x["title"], "severity": x["severity"]} for x in p["recommendations"][:4]
        ],
    }


@router.get("/showcase")
def showcase():
    """Figures for the landing page, computed from the demo dataset rather than typed in."""
    return _showcase()
