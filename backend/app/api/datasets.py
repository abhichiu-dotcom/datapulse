"""Datasets: import, inspect, clean, chart."""

import io
import re
from typing import Annotated, Any
from urllib.parse import quote

from fastapi import APIRouter, File, UploadFile
from fastapi.responses import Response
from sqlalchemy import func, select

from ..config import get_settings
from ..db import Dataset, DatasetVersion, Experiment
from ..errors import AppError, NotFound, Unprocessable
from ..schemas import ChartSpec, DemoBody, OperationsBody, RenameBody, RowsQuery, VersionBody
from ..services import demo, eda, storage
from ..services.ingest import parse_upload
from ..services.jsonsafe import clean
from ..services.ml.supervised import suggest_features
from ..services.profiling import profile
from ..services.transform import apply_filters, apply_operation, need
from .deps import Db, OwnDataset, Ws, version_of

router = APIRouter(prefix="/datasets", tags=["datasets"])


def frame(d: Dataset):
    return storage.load_frame(d.id, d.current_version)


def pulse(v: DatasetVersion) -> list[dict[str, Any]]:
    """Compact per-column shape used to draw a dataset's fingerprint."""
    out = []
    for c in v.profile["columns"][:24]:
        s = c["stats"]
        counts = (
            s["histogram"]["counts"] if "histogram" in s else [t["count"] for t in s.get("top", [])] or [1]
        )
        out.append({"name": c["name"], "type": c["type"], "counts": counts, "missing_pct": c["missing_pct"]})
    return out


def brief(d: Dataset) -> dict[str, Any]:
    v = version_of(d)
    return clean(
        {
            "id": d.id,
            "name": d.name,
            "source": d.source,
            "description": d.description,
            "version": d.current_version,
            "rows": v.rows,
            "columns": v.columns,
            "quality": v.profile["quality"]["score"],
            "grade": v.profile["quality"]["grade"],
            "created_at": d.created_at,
            "updated_at": v.created_at,
            "pulse": pulse(v),
        }
    )


def detail(d: Dataset) -> dict[str, Any]:
    return brief(d) | clean(
        {
            "profile": version_of(d).profile,
            "versions": [
                {
                    "number": v.number,
                    "operation": v.operation,
                    "rows": v.rows,
                    "columns": v.columns,
                    "quality": v.profile["quality"]["score"],
                    "created_at": v.created_at,
                }
                for v in d.versions
            ],
        }
    )


def _create(db, ws, df, name: str, source: str, description: str = "") -> Dataset:
    count = db.scalar(select(func.count()).select_from(Dataset).where(Dataset.workspace_id == ws.id))
    if count >= get_settings().max_datasets_per_workspace:
        raise AppError("This workspace is full. Delete a dataset to add another.", status=409, code="limit")
    prof = profile(df)
    d = Dataset(workspace_id=ws.id, name=name, source=source, description=description)
    db.add(d)
    db.flush()
    d.versions.append(
        DatasetVersion(
            number=1,
            operation="Imported",
            sha256=storage.save_frame(d.id, 1, df),
            rows=len(df),
            columns=df.shape[1],
            profile=prof,
        )
    )
    db.commit()
    return d


@router.get("")
def list_datasets(db: Db, ws: Ws):
    return [
        brief(d)
        for d in db.scalars(
            select(Dataset).where(Dataset.workspace_id == ws.id).order_by(Dataset.created_at.desc())
        )
    ]


@router.post("", status_code=201)
def upload(db: Db, ws: Ws, file: Annotated[UploadFile, File()]):
    limit = get_settings().max_upload_mb * 1024 * 1024
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise AppError(
            f"That file is larger than {get_settings().max_upload_mb} MB.", status=413, code="too_large"
        )
    df, kind = parse_upload(file.filename or "", raw)
    stem = re.sub(r"\.[^.]+$", "", (file.filename or "Dataset").replace("\\", "/").rsplit("/", 1)[-1])
    name = re.sub(r"[\x00-\x1f<>]", "", re.sub(r"[_-]+", " ", stem)).strip()[:120] or "Dataset"
    return detail(_create(db, ws, df, name, kind))


@router.get("/demos")
def demos():
    return [{"key": k, **v} for k, v in demo.DEMOS.items()]


@router.post("/demo", status_code=201)
def load_demo(body: DemoBody, db: Db, ws: Ws):
    info = demo.DEMOS[body.key]
    return detail(_create(db, ws, demo.load(body.key), info["name"], "demo", info["description"]))


@router.get("/{dataset_id}")
def get_dataset(d: OwnDataset):
    return detail(d)


@router.patch("/{dataset_id}")
def rename_dataset(body: RenameBody, d: OwnDataset, db: Db):
    d.name = body.name.strip() or d.name
    db.commit()
    return brief(d)


@router.delete("/{dataset_id}", status_code=204)
def delete_dataset(d: OwnDataset, db: Db):
    runs = [r.id for e in db.scalars(select(Experiment).where(Experiment.dataset_id == d.id)) for r in e.runs]
    dataset_id = d.id
    db.delete(d)
    db.commit()
    storage.delete_frames(dataset_id)
    for r in runs:
        storage.delete_model(r)


@router.post("/{dataset_id}/rows")
def rows(q: RowsQuery, d: OwnDataset):
    df = frame(d)
    total = len(df)
    df = apply_filters(df, [f.model_dump() for f in q.filters])
    if q.sort:
        df = df.sort_values(need(df, q.sort), ascending=not q.descending, kind="stable", na_position="last")
    start = (q.page - 1) * q.page_size
    part = df.iloc[start : start + q.page_size]
    return {
        "total": total,
        "matched": len(df),
        "page": q.page,
        "page_size": q.page_size,
        "columns": list(df.columns),
        "rows": [
            {"i": int(i) + 1, "v": clean(list(r))}
            for i, r in zip(part.index, part.itertuples(index=False, name=None), strict=True)
        ],
    }


@router.post("/{dataset_id}/operations")
def operations(body: OperationsBody, d: OwnDataset, db: Db):
    """Apply cleaning steps in order. Each becomes its own version; all succeed or none do."""
    df = frame(d)
    added = []
    for op in body.operations:
        df, label = apply_operation(df, op.model_dump(exclude_none=True))
        if len(df) < 2:
            raise Unprocessable("That would leave fewer than two rows, so nothing was changed.")
        added.append((df, label))
    for v in [
        v for v in d.versions if v.number > d.current_version
    ]:  # undone steps are replaced, unless an experiment used them
        used = db.scalar(
            select(func.count())
            .select_from(Experiment)
            .where(Experiment.dataset_id == d.id, Experiment.dataset_version == v.number)
        )
        if not used:
            d.versions.remove(v)
            storage.delete_frames(d.id, v.number)
    db.flush()
    n = max(v.number for v in d.versions)
    for f, label in added:
        n += 1
        d.versions.append(
            DatasetVersion(
                number=n,
                operation=label,
                sha256=storage.save_frame(d.id, n, f),
                rows=len(f),
                columns=f.shape[1],
                profile=profile(f),
            )
        )
    d.current_version = n
    db.commit()
    return detail(d) | {"applied": [label for _, label in added]}


@router.post("/{dataset_id}/version")
def switch_version(body: VersionBody, d: OwnDataset, db: Db):
    d.current_version = version_of(d, body.version).number
    db.commit()
    return detail(d)


@router.get("/{dataset_id}/export")
def export(d: OwnDataset):
    df = frame(d).copy()
    for c in df.columns:  # stop spreadsheet apps from running cells such as "=cmd()"
        if df[c].dtype == object:
            df[c] = df[c].map(
                lambda v: "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "@", "\t", "\r") else v
            )
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    name = quote(f"{d.name} v{d.current_version}.csv")
    return Response(
        buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"},
    )


@router.get("/{dataset_id}/correlations")
def get_correlations(d: OwnDataset, method: str = "pearson"):
    if method not in ("pearson", "spearman"):
        raise NotFound("Use pearson or spearman.")
    return eda.correlations(frame(d), method)


@router.get("/{dataset_id}/relationships")
def get_relationships(d: OwnDataset, target: str | None = None):
    return eda.relationships(frame(d), target)


@router.post("/{dataset_id}/chart")
def get_chart(spec: ChartSpec, d: OwnDataset):
    return eda.chart(frame(d), spec.model_dump())


@router.get("/{dataset_id}/feature-suggestions")
def get_suggestions(d: OwnDataset, target: str):
    return suggest_features(frame(d), target)
