"""Small shared helpers."""
from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

log = logging.getLogger("asi_shapes")


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")


def norm(name: Any) -> str:
    """Normalise a column name: lowercase, drop everything that is not a letter or digit."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


class _Enc(json.JSONEncoder):
    def default(self, o):  # numpy / pandas friendly
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp,)):
            return o.isoformat()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(obj: Any, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, cls=_Enc, sort_keys=False))


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _strkeys(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _strkeys(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_strkeys(v) for v in o]
    return o


def stable_hash(obj: Any) -> str:
    s = json.dumps(_strkeys(obj), sort_keys=True, cls=_Enc)
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def weighted_quantile(values, q, weights=None) -> float:
    """Weighted quantile (inverse-CDF). Ignores NaNs. Unweighted if weights is None."""
    v = np.asarray(values, dtype=float)
    ok = ~np.isnan(v)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        ok &= ~np.isnan(w) & (w > 0)
        w = w[ok]
    v = v[ok]
    if v.size == 0:
        return float("nan")
    if weights is None:
        return float(np.quantile(v, q))
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) - 0.5 * w
    cw /= w.sum()
    return float(np.interp(q, cw, v))


def weighted_median(values, weights=None) -> float:
    return weighted_quantile(values, 0.5, weights)


def label_of(cfg: dict, fy: int) -> str:
    return cfg["year_labels"][int(fy)]


def jsonable(o: Any) -> Any:
    """Recursively convert numpy / NaN values into plain JSON-safe Python (NaN -> None)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if (np.isnan(o) or np.isinf(o)) else float(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    return o
