"""Dataset snapshots (Parquet) and trained models (joblib) on disk.

joblib files can execute code when loaded, so only files this server wrote are ever loaded,
and only after their SHA-256 matches the hash kept in the database.
"""

import hashlib
import io
import re
import shutil
from collections import OrderedDict
from pathlib import Path
from threading import Lock
from typing import Any

import joblib
import pandas as pd

from ..config import get_settings
from ..errors import AppError

_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
_lock = Lock()
_CACHE_SIZE = 8


def _path(kind: str, *parts: str) -> Path:
    for p in parts:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", p) or ".." in p:
            raise ValueError("unsafe path component")
    path = get_settings().storage_dir / kind / Path(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def save_frame(dataset_id: str, version: int, df: pd.DataFrame) -> str:
    buf = io.BytesIO()
    df.to_parquet(buf, index=False)
    raw = buf.getvalue()
    _path("datasets", dataset_id, f"v{version}.parquet").write_bytes(raw)
    with _lock:
        _cache.pop(f"{dataset_id}:{version}", None)
    return hashlib.sha256(raw).hexdigest()


def load_frame(dataset_id: str, version: int) -> pd.DataFrame:
    """Returns a cached frame. Treat it as read-only; copy before changing it."""
    key = f"{dataset_id}:{version}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    path = _path("datasets", dataset_id, f"v{version}.parquet")
    if not path.exists():
        raise AppError(
            "The stored data for this dataset is missing. Upload it again.", status=410, code="data_gone"
        )
    df = pd.read_parquet(path)
    for c in df.columns:
        if df[c].dtype == "string" or str(df[c].dtype) == "str":
            df[c] = df[c].astype(object).where(df[c].notna(), None)
    with _lock:
        _cache[key] = df
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
    return df


def delete_frames(dataset_id: str, version: int | None = None) -> None:
    with _lock:
        for k in [k for k in _cache if k.startswith(f"{dataset_id}:")]:
            _cache.pop(k)
    if version is None:
        shutil.rmtree(_path("datasets", dataset_id, "x").parent, ignore_errors=True)
    else:
        _path("datasets", dataset_id, f"v{version}.parquet").unlink(missing_ok=True)


def save_model(run_id: str, obj: Any) -> str:
    path = _path("models", f"{run_id}.joblib")
    joblib.dump(obj, path, compress=3)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_model(run_id: str, sha256: str) -> Any:
    path = _path("models", f"{run_id}.joblib")
    if not path.exists():
        raise AppError(
            "This model's file is no longer available. Train it again.", status=410, code="model_gone"
        )
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise AppError("This model's file failed its integrity check.", status=409, code="model_integrity")
    return joblib.load(io.BytesIO(raw))


def delete_model(run_id: str) -> None:
    _path("models", f"{run_id}.joblib").unlink(missing_ok=True)
