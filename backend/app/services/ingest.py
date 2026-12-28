"""Turn an untrusted upload into a tidy DataFrame.

Safety: extension allow-list, size/row/column limits, zip-bomb check for xlsx, and no
format that can execute code. Files are parsed and re-written as Parquet; the original
upload is never stored or served.
"""

import io
import json
import re
import warnings
import zipfile
from pathlib import PurePath

import numpy as np
import pandas as pd

from ..config import get_settings
from ..errors import Unprocessable

ALLOWED = {".csv": "csv", ".tsv": "csv", ".json": "json", ".xlsx": "xlsx"}
MISSING = ["", "na", "n/a", "nan", "null", "none", "-", "--", "?", "missing", "unknown"]
TRUE_FALSE = [{"true", "false"}, {"yes", "no"}, {"y", "n"}, {"t", "f"}]


def parse_upload(filename: str, raw: bytes) -> tuple[pd.DataFrame, str]:
    suffix = PurePath(filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise Unprocessable("That file type isn't supported. Upload a CSV, TSV, JSON or XLSX file.")
    if not raw.strip():
        raise Unprocessable("That file is empty.")
    kind = ALLOWED[suffix]
    try:
        df = {"csv": _csv, "json": _json, "xlsx": _xlsx}[kind](raw)
    except Unprocessable:
        raise
    except Exception as exc:
        raise Unprocessable(
            f"This {kind.upper()} file couldn't be read. Check that it opens elsewhere."
        ) from exc
    return tidy(df), kind


def _csv(raw: bytes) -> pd.DataFrame:
    if b"\x00" in raw[:4096]:
        raise Unprocessable("This looks like a binary file, not a CSV.")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    limit = get_settings().max_rows + 1
    head = text[:20_000].split("\n", 1)[0]
    sep = max([",", ";", "\t", "|"], key=head.count)
    return pd.read_csv(io.StringIO(text), sep=sep, nrows=limit, low_memory=False, keep_default_na=False)


def _json(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8-sig")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:  # JSON Lines
        data = [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(data, dict):
        lists = [v for v in data.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
        data = lists[0] if lists else data
    df = pd.json_normalize(data) if isinstance(data, list) else pd.DataFrame(data)
    for col in df.columns:  # nested lists/dicts can't be analysed or hashed
        if df[col].map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(lambda v: json.dumps(v) if isinstance(v, (list, dict)) else v)
    return df


def _xlsx(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        if sum(i.file_size for i in z.infolist()) > 40 * get_settings().max_upload_mb * 1024 * 1024 // 4:
            raise Unprocessable("This workbook expands to far more data than its file size suggests.")
    return pd.read_excel(io.BytesIO(raw), engine="openpyxl", nrows=get_settings().max_rows + 1)


def tidy(df: pd.DataFrame) -> pd.DataFrame:
    s = get_settings()
    df = df.dropna(axis=1, how="all") if len(df) else df
    if df.shape[1] == 0 or len(df) < 2:
        raise Unprocessable("The file needs at least one column and two rows of data.")
    if len(df) > s.max_rows:
        raise Unprocessable(f"This file has more than {s.max_rows:,} rows, which is the current limit.")
    if df.shape[1] > s.max_columns:
        raise Unprocessable(f"This file has more than {s.max_columns} columns, which is the current limit.")
    df = df.reset_index(drop=True)
    df.columns = _unique_names(df.columns)
    return pd.DataFrame({c: coerce(df[c]) for c in df.columns})


def _unique_names(cols) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, c in enumerate(cols):
        name = re.sub(r"\s+", " ", str(c)).strip()[:80] or f"column_{i + 1}"
        if re.fullmatch(r"Unnamed: \d+", name):
            name = f"column_{i + 1}"
        base = name
        while name in seen:
            seen[base] += 1
            name = f"{base}_{seen[base]}"
        seen.setdefault(name, 1)
        out.append(name)
    return out


def coerce(s: pd.Series) -> pd.Series:
    """Infer a storage type. A conversion is kept only if it loses under 5% of values."""
    if pd.api.types.is_bool_dtype(s):
        return s.astype("boolean")
    if pd.api.types.is_numeric_dtype(s):
        return s.astype(float) if s.isna().any() else s
    if pd.api.types.is_datetime64_any_dtype(s):
        return pd.to_datetime(s, utc=True).dt.tz_localize(None).astype("datetime64[us]")

    text = s.map(
        lambda v: None if v is None or v is pd.NaT or (isinstance(v, float) and np.isnan(v)) else str(v)
    )
    lowered = text.str.strip().str.lower()
    text = text.mask(lowered.isin(MISSING))
    present = text.dropna()
    if present.empty:
        return text.astype(object)
    low = present.str.strip().str.lower()
    if set(low.unique()) in TRUE_FALSE:
        return (
            text.str.strip()
            .str.lower()
            .map(
                {
                    "true": True,
                    "yes": True,
                    "y": True,
                    "t": True,
                    "false": False,
                    "no": False,
                    "n": False,
                    "f": False,
                }
            )
            .astype("boolean")
        )

    # Leading zeros mean codes (ZIPs, phone numbers), not quantities.
    if not low.str.fullmatch(r"0\d+").any():
        num = pd.to_numeric(
            present.str.strip().str.replace(r"^[$€£₹]|%$|(?<=\d),(?=\d{2,3}\b)", "", regex=True),
            errors="coerce",
        )
        if num.notna().mean() >= 0.95:
            out = num.reindex(s.index)
            whole = out.notna().all() and (out % 1 == 0).all() and out.abs().max() < 2**53
            return out.astype("int64") if whole else out.astype(float)

    if low.str.contains(r"\d{1,4}[-/ .]\w{1,9}[-/ .]\d{1,4}|\d{4}-\d{2}", regex=True).mean() >= 0.95:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dt = pd.to_datetime(present, errors="coerce", format="mixed", utc=True)
        if dt.notna().mean() >= 0.95:
            return dt.dt.tz_localize(None).reindex(s.index).astype("datetime64[us]")
    return text.astype(object)
