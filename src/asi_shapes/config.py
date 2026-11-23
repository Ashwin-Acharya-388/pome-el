"""Configuration loading and path handling."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

PKG_ROOT = Path(__file__).resolve().parents[2]


def _merge(a: dict, b: dict) -> dict:
    out = deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = deepcopy(v)
    return out


def load_config(path: str | Path | None = None, root: str | Path | None = None,
                overrides: dict | None = None) -> dict:
    """Load config.yaml. `root` is the project root that relative paths resolve against."""
    root = Path(root) if root else PKG_ROOT
    cfg_path = Path(path) if path else root / "config" / "config.yaml"
    if not cfg_path.exists():
        cfg_path = PKG_ROOT / "config" / "config.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    if overrides:
        cfg = _merge(cfg, overrides)
    cfg["_root"] = str(root)
    # make sure year keys are ints
    for key in ("year_labels",):
        cfg[key] = {int(k): v for k, v in cfg[key].items()}
    cfg["staff_layout"] = {(k if k == "default" else int(k)): v for k, v in cfg["staff_layout"].items()}
    cfg["automation"]["price_index"] = {int(k): float(v) for k, v in cfg["automation"]["price_index"].items()}
    return cfg


def with_overrides(cfg: dict, overrides: dict) -> dict:
    return _merge(cfg, overrides)


def path(cfg: dict, key: str) -> Path:
    """Resolve cfg['paths'][key] against the project root (absolute paths are kept)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else Path(cfg["_root"]) / p


def ensure(cfg: dict, key: str) -> Path:
    p = path(cfg, key)
    p.mkdir(parents=True, exist_ok=True)
    return p


def staff_items(cfg: dict, fy: int) -> int:
    return int(cfg["staff_layout"].get(int(fy), cfg["staff_layout"]["default"]))
