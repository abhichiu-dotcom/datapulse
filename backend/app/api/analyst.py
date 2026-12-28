"""The AI analyst conversation for one dataset."""

import logging

from fastapi import APIRouter
from sqlalchemy import delete, select

from ..config import get_settings
from ..db import Experiment, Message
from ..schemas import AskBody
from ..services import storage
from ..services.analyst import builtin, llm
from ..services.analyst.tools import Context
from ..services.jsonsafe import clean
from .deps import Db, OwnDataset, Ws, version_of
from .experiments import headline, leader

router = APIRouter(prefix="/datasets/{dataset_id}/analyst", tags=["analyst"])
log = logging.getLogger("datapulse.analyst")


def _shape(m: Message):
    return clean(
        {"id": m.id, "role": m.role, "content": m.content, "meta": m.meta, "created_at": m.created_at}
    )


def _experiments(db, d) -> list[dict]:
    out = []
    for e in db.scalars(
        select(Experiment)
        .where(Experiment.dataset_id == d.id, Experiment.status == "done")
        .order_by(Experiment.created_at.desc())
        .limit(8)
    ):
        top = leader(e)
        if top is None:
            continue
        out.append(
            {
                "experiment": e.name,
                "kind": e.summary["kind"],
                "target": e.config.get("target") or e.config.get("value"),
                "dataset_version": e.dataset_version,
                "best": top.model,
                "primary": e.summary["primary"],
                "positive": e.summary.get("positive"),
                "test": top.metrics.get("test") or top.metrics,
                "baseline": headline(e, next((r for r in e.runs if r.model == "baseline"), None)),
                "all_models": [{"model": r.model, "score": headline(e, r)} for r in e.runs],
                "importance": (top.artifacts.get("importance") or [])[:6],
                "warnings": e.summary.get("warnings") or [],
            }
        )
    return clean(out)


@router.get("")
def history(d: OwnDataset, db: Db):
    return [
        _shape(m)
        for m in db.scalars(select(Message).where(Message.dataset_id == d.id).order_by(Message.created_at))
    ]


@router.delete("", status_code=204)
def clear(d: OwnDataset, db: Db):
    db.execute(delete(Message).where(Message.dataset_id == d.id))
    db.commit()


@router.post("")
def ask(body: AskBody, d: OwnDataset, db: Db, ws: Ws):
    s = get_settings()
    question = body.question.strip()
    ctx = Context(
        d.name, storage.load_frame(d.id, d.current_version), version_of(d).profile, _experiments(db, d)
    )
    past = list(
        db.scalars(
            select(Message).where(Message.dataset_id == d.id).order_by(Message.created_at.desc()).limit(8)
        )
    )[::-1]
    while past and past[0].role != "user":
        past.pop(0)
    meta: dict = {"engine": "builtin", "dataset_version": d.current_version}
    result = None
    if s.llm_enabled and ws.settings.get("use_llm", True):
        try:
            result = llm.answer(
                s,
                [{"role": m.role, "content": m.content} for m in past]
                + [{"role": "user", "content": question}],
                ctx,
            )
            meta |= {"engine": "llm", "model": s.llm_model, "unsupported": result["unsupported"]}
        except llm.LLMUnavailable as exc:
            log.warning("LLM unavailable, using the built-in analyst: %s", exc.message)
            meta["fallback"] = exc.message
    if result is None:
        result = builtin.answer(question, ctx)
    meta["evidence"] = result["evidence"]
    user = Message(dataset_id=d.id, role="user", content=question)
    db.add(user)
    db.flush()
    reply = Message(dataset_id=d.id, role="assistant", content=result["content"], meta=clean(meta))
    db.add(reply)
    db.commit()
    return [_shape(user), _shape(reply)]
