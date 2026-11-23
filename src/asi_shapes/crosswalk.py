"""Column-name resolution across ASI years.

Strategy (first hit wins):
  1. manual override in config/column_overrides.yaml
  2. alias given for that exact year in the crosswalk CSV
  3. extra aliases below (include GUESSED names for years the crosswalk marks CHECK)
  4. union of every alias the crosswalk lists for any year
Names are compared after normalisation (lowercase, letters and digits only).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from . import config as C
from .utils import norm

# Extra aliases. Entries marked (guess) are NOT verified against real ASI files;
# run `asi-shapes inspect` on the real data and use column_overrides.yaml where they miss.
EXTRA_ALIASES: dict[str, dict[str, list[str]]] = {
    "A": {
        "dsl": ["dsl", "a1"], "state": ["state_cd", "a7", "state"], "multiplier": ["mult", "multiplier"],
        "nic5_return": ["ind_cd_return", "a5"], "nic4_frame": ["ind_cd_frame", "a4"],
        "status": ["unit_status", "a12"], "n_units": ["no_of_units", "a11"], "scheme": ["scheme", "a3"],
        "rural_urban": ["rural_urban_cd", "a9"],
    },
    "B": {"dsl": ["dsl", "ab01"], "formal_training": ["b11"]},
    "C": {
        "dsl": ["dsl", "ac01"], "asset_sno": ["sno", "c_11", "c11"],
        "gross_open": ["grossvalueopening", "c_13"], "gross_addition": ["grossvalueactualaddition", "c_15"],
        "gross_close": ["grossvalueclose", "c_17"], "net_close": ["nvc", "c_113"],
        "dep_year": ["depprovidedduringtheyear", "c_19"],
    },
    # Block E: only 2016-17 and 2023-24 verified; other years are (guess) = 2023-24 style.
    "E": {
        "dsl": ["dsl", "ae01", "ae1"],
        "staff_sno": ["sno", "ei1", "ei01"],
        "mandays_mfg": ["mandaysworkedmanuf", "ei3", "ei03"],
        "mandays_nonmfg": ["mandaysworkednonmanu", "ei4", "ei04"],
        "mandays_total": ["mandaysworkedtotal", "ei5", "ei05"],
        "avg_persons": ["avgnoofpersonsworked", "ei6", "ei06"],
        "mandays_paid": ["noofmandayspaidfor", "ei7", "ei07"],
        "wages": ["wagessalary", "ei8", "ei08"],
    },
    # Blocks H, I, J (all guesses from partial notes: H11/H13/H16, HI1/HI6, II1/II6, J11/J13/J17/J113, AJ01).
    "H": {"dsl": ["dsl", "ah01", "ah1"], "item": ["h11", "hi1", "h_11"], "value": ["h16", "hi6", "h_16"],
          # verified: 2023-24 labels HI4 = unit of quantity (code), HI5 = quantity consumed; 2016-17 UnitOfQty, QtyConsumed
          "unit": ["h14", "hi4", "unitofqty"], "qty": ["h15", "hi5", "qtyconsumed"]},
    "I": {"dsl": ["dsl", "ai01", "ai1"], "item": ["i11", "ii1", "i_11"], "value": ["i16", "ii6", "i_16"]},
    "J": {"dsl": ["dsl", "aj01", "aj1"], "item": ["j11", "ij1", "j_11"],
          "value": ["j17", "j_17", "exfactoryvalue", "j113"]},
    # Block F (verified: 2023-24 .sav labels F2A/F2B repair & maintenance of buildings / other fixed assets,
    # F3 operating expenses, F5 insurance, F6 rent for plant & machinery, F7 R&D expenses, F8 rent for buildings,
    # F9 rent for land / royalties, F10 interest paid; 2016-17 descriptive names are in the same column order)
    "F": {"dsl": ["dsl", "af01"], "rep_building": ["repmaintbuildgotherconst", "f2a"],
          "rep_other": ["repmaintotherfixedassetsoperatin", "f2b"], "op_exp": ["opexpenses", "f3"],
          "insurance": ["inscharges", "f5"], "rent_pm": ["rentpaidplantmachothfixassets", "f6"],
          "rd_exp": ["exprd", "f7"], "rent_building": ["rentpaidbuild", "f8"],
          "rent_land": ["rentpaidlandleaseroyalmines", "f9"], "interest": ["intpaid", "f10"]},
}

REQUIRED: dict[str, list[str]] = {
    "A": ["dsl", "state", "multiplier"],
    "B": ["dsl"],
    "C": ["dsl", "asset_sno", "gross_open", "gross_addition", "gross_close"],
    "E": ["dsl", "staff_sno", "avg_persons"],
    "H": ["dsl", "value"], "I": ["dsl", "value"], "J": ["dsl", "value"], "F": ["dsl"],
}
ANY_OF = {"A": [["nic5_return", "nic4_frame"]]}
OPTIONAL_BLOCKS = {"B", "F", "H", "I", "J"}


class ColumnResolutionError(RuntimeError):
    pass


def _clean_alias(cell) -> str | None:
    if cell is None or (isinstance(cell, float) and pd.isna(cell)):
        return None
    s = str(cell).strip()
    if not s or s.upper().startswith("CHECK") or s.upper().startswith("NOT COLLECTED"):
        return None
    return norm(s.split()[0])


class Resolver:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        cw = pd.read_csv(C.path(cfg, "crosswalk"), dtype=str)
        self.year_alias: dict[tuple[str, str, int], str] = {}
        self.union_alias: dict[tuple[str, str], list[str]] = {}
        label_to_fy = {v: k for k, v in cfg["year_labels"].items()}
        for _, r in cw.iterrows():
            for label, fy in label_to_fy.items():
                if label not in cw.columns:
                    continue
                a = _clean_alias(r[label])
                if a:
                    self.year_alias[(r["block"], r["standard_name"], fy)] = a
                    lst = self.union_alias.setdefault((r["block"], r["standard_name"]), [])
                    if a not in lst:
                        lst.append(a)
        ov = C.path(cfg, "column_overrides")
        raw = yaml.safe_load(ov.read_text()) if ov.exists() else {}
        self.overrides = {int(y): v for y, v in (raw or {}).items()}

    def candidates(self, block: str, std: str, fy: int) -> list[str]:
        out: list[str] = []
        o = self.overrides.get(int(fy), {}).get(block, {}).get(std)
        if o:
            out.append(norm(o))
        ya = self.year_alias.get((block, std, int(fy)))
        if ya:
            out.append(ya)
        out += [norm(x) for x in EXTRA_ALIASES.get(block, {}).get(std, [])]
        out += self.union_alias.get((block, std), [])
        seen, res = set(), []
        for x in out:
            if x not in seen:
                seen.add(x)
                res.append(x)
        return res

    def standard_names(self, block: str) -> list[str]:
        names = {s for (b, s) in self.union_alias if b == block}
        names |= set(EXTRA_ALIASES.get(block, {}))
        return sorted(names)

    def resolve(self, df: pd.DataFrame, block: str, fy: int) -> tuple[dict[str, str], list[dict]]:
        """Return ({standard_name: actual_column}, log rows). Raises if required fields are missing."""
        colmap: dict[str, str] = {}
        for c in df.columns:
            colmap.setdefault(norm(c), c)
        mapping: dict[str, str] = {}
        used: set[str] = set()
        log: list[dict] = []
        for std in self.standard_names(block):
            hit = None
            for cand in self.candidates(block, std, fy):
                if cand in colmap and colmap[cand] not in used:
                    hit = colmap[cand]
                    break
            if hit is not None:
                mapping[std] = hit
                used.add(hit)
            log.append({"year": self.cfg["year_labels"][int(fy)], "block": block, "standard_name": std,
                        "source_column": hit if hit is not None else ""})
        missing = [s for s in REQUIRED.get(block, []) if s not in mapping]
        for group in ANY_OF.get(block, []):
            if not any(g in mapping for g in group):
                missing.append(" or ".join(group))
        if missing:
            raise ColumnResolutionError(
                f"Block {block}, {self.cfg['year_labels'][int(fy)]}: could not resolve {missing}. "
                f"Columns found: {list(df.columns)}. Add them to config/column_overrides.yaml.")
        return mapping, log


def staff_map(cfg: dict, n_items: int) -> dict[int, str]:
    """Map Block E row number -> standard staff category for a 9- or 10-item layout."""
    sc = pd.read_csv(C.path(cfg, "staff_crosswalk"), dtype=str)
    col = "sno_2023_24" if n_items >= 10 else "sno_2016_17_to_2022_23"
    out: dict[int, str] = {}
    for _, r in sc.iterrows():
        v = str(r[col]).strip()
        if v.isdigit():
            out[int(v)] = r["standard_category"]
    return out
