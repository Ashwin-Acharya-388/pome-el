import pandas as pd
import pytest

from asi_shapes import config as C
from asi_shapes import io as aio
from asi_shapes.crosswalk import ColumnResolutionError, Resolver, staff_map
from asi_shapes.utils import norm


def test_norm():
    assert norm("c_13") == "c13" and norm("ISO_cert") == "isocert" and norm(" AE01 ") == "ae01"


def test_check_cells_are_not_aliases(cfg):
    r = Resolver(cfg)
    assert (("A", "dsl", 2020) not in r.year_alias)          # 2020-21 is CHECK in the crosswalk
    assert "check" not in r.union_alias[("A", "dsl")]
    assert ("B", "formal_training", 2016) not in r.year_alias  # NOT COLLECTED


def test_all_synthetic_years_resolve(run):
    cfg = run["cfg"]
    r = Resolver(cfg)
    for fy in cfg["years"]:
        for blk in "ABCE":
            df = aio.read_block(cfg, fy, blk)
            mp, _ = r.resolve(df, blk, fy)
            assert "dsl" in mp


def test_missing_required_gives_clear_error(cfg):
    r = Resolver(cfg)
    df = pd.DataFrame({"foo": [1], "bar": [2]})
    with pytest.raises(ColumnResolutionError) as e:
        r.resolve(df, "A", 2016)
    assert "Columns found" in str(e.value) and "foo" in str(e.value)


def test_override_wins(cfg, tmp_path):
    ov = tmp_path / "ov.yaml"
    ov.write_text("2020:\n  A: {dsl: weird_key, state: st, multiplier: mm, nic5_return: n5}\n")
    cfg2 = C.with_overrides(cfg, {"paths": {"column_overrides": str(ov)}})
    r = Resolver(cfg2)
    df = pd.DataFrame({"weird_key": [1], "st": [1], "mm": [1.0], "n5": [10111]})
    mp, _ = r.resolve(df, "A", 2020)
    assert mp["dsl"] == "weird_key" and mp["multiplier"] == "mm"


def test_staff_layouts(cfg):
    old, new = staff_map(cfg, 9), staff_map(cfg, 10)
    assert old[4] == "contract_workers" and new[5] == "contract_workers"
    assert old[6] == "supervisory_managerial_staff" and new[7] == "supervisory_managerial_staff"
    assert "transgender_workers_direct" in new.values() and "transgender_workers_direct" not in old.values()
    assert old[3] == "direct_workers_subtotal" and new[4] == "direct_workers_subtotal"
