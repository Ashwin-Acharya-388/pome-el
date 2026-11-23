"""Reading raw ASI block files (csv / txt / parquet / dta / sav) from data/raw/<year>/."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from . import config as C
from .utils import log

_BLOCK_RE = re.compile(r"(?:blk|block|bl)[ _\-]*([a-j])(?![a-z])", re.I)
EXTS = {".csv", ".txt", ".tsv", ".parquet", ".dta", ".sav"}


def year_dir(cfg: dict, fy: int) -> Path | None:
    root = C.path(cfg, "raw")
    for name in (cfg["year_labels"][int(fy)], str(fy), cfg["year_labels"][int(fy)].replace("-", "_")):
        d = root / name
        if d.is_dir():
            return d
    return None


def detect_block(path: Path) -> str | None:
    m = _BLOCK_RE.search(path.stem)
    return m.group(1).upper() if m else None


def list_block_files(cfg: dict, fy: int) -> dict[str, list[Path]]:
    d = year_dir(cfg, fy)
    out: dict[str, list[Path]] = {}
    if d is None:
        return out
    for p in sorted(d.rglob("*")):
        if p.is_file() and p.suffix.lower() in EXTS:
            b = detect_block(p)
            if b:
                out.setdefault(b, []).append(p)
    return out


def read_table(path: Path, nrows: int | None = None) -> pd.DataFrame:
    s = path.suffix.lower()
    if s == ".parquet":
        df = pd.read_parquet(path)
        return df.head(nrows) if nrows else df
    if s == ".sav":  # SPSS (2023-24 is distributed only in this format); value labels are NOT applied
        import pyreadstat
        df, _ = pyreadstat.read_sav(str(path), apply_value_formats=False, row_limit=nrows or 0)
        return df
    if s == ".dta":
        return pd.read_stata(path, convert_categoricals=False).head(nrows) if nrows else \
            pd.read_stata(path, convert_categoricals=False)
    return pd.read_csv(path, sep=None, engine="python", nrows=nrows, dtype=str, encoding_errors="replace") \
        if s in {".txt", ".tsv"} else pd.read_csv(path, nrows=nrows, dtype=str, low_memory=False)


def read_block(cfg: dict, fy: int, block: str) -> pd.DataFrame | None:
    files = list_block_files(cfg, fy).get(block)
    if not files:
        return None
    parts = [read_table(p) for p in files]
    df = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
    log.info("read %s block %s: %d rows from %d file(s)", cfg["year_labels"][int(fy)], block, len(df), len(files))
    return df


def to_num(s: pd.Series) -> pd.Series:
    if s.dtype == object or str(s.dtype).startswith("str"):
        s = s.astype("string").str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s, errors="coerce")


def key_str(s: pd.Series) -> pd.Series:
    """Normalise an identifier column to a clean string (drops trailing .0, whitespace)."""
    out = s.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    return out
