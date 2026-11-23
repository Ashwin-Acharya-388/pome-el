import numpy as np
import pandas as pd
import pytest

from asi_shapes import config as C
from asi_shapes import harmonise as hm
from asi_shapes import io as aio
from asi_shapes.synthetic import generate
from conftest import make_cfg


@pytest.fixture(scope="module")
def table(run):
    return pd.read_parquet(C.path(run["cfg"], "interim") / "harmonised_all.parquet")


def test_years_and_unique_ids(table, cfg):
    assert sorted(table["fy"].unique()) == cfg["years"]
    assert table["factory_id"].is_unique
    # DSL values may repeat across years (they mean different factories); ids are year-qualified
    assert table.groupby("fy")["dsl"].apply(lambda s: s.is_unique).all()


def test_staff_recode_matches_truth(table, run):
    """Recomputed persons equal the totals reported in Block E rows (9-item and 10-item layouts)."""
    e = table[table["has_block_e"]]
    assert (e["persons"] - e["rep_total_emp"]).abs().max() < 1e-6
    assert (e["p_total_workers"] - e["rep_total_workers"]).abs().max() < 1e-6
    assert (e["p_direct"] - e["rep_direct"]).abs().max() < 1e-6


def test_transgender_only_from_2023(table):
    assert table.loc[table["fy"] < 2023, "p_trans"].fillna(0).sum() == 0
    assert table.loc[table["fy"] == 2023, "p_trans"].sum() > 0


def test_closed_factories_have_no_block_e(table):
    assert (table.loc[table["status"] != 1, "has_block_e"] == False).all()  # noqa: E712
    share_open = (table["status"] == 1).mean()
    assert 0.78 < share_open < 0.88


def test_c_total_row_not_double_counted(table, cfg):
    """Gross closing capital must equal the sum over the 7 asset rows, with and without a total row (2019-20 has none)."""
    for fy in (2016, 2019):
        raw = aio.read_block(cfg, fy, "C")
        gc_col = [c for c in raw.columns if c.lower() in ("c_17", "grossvalueclose")][0]
        dsl_col = [c for c in raw.columns if c.lower() in ("ac01", "dsl")][0]
        sno_col = [c for c in raw.columns if c.lower() in ("c_11", "sno")][0]
        raw[gc_col] = pd.to_numeric(raw[gc_col])
        true = raw[raw[sno_col].astype(int) <= 7].groupby(dsl_col)[gc_col].sum()
        got = table[table["fy"] == fy].set_index("dsl")["gross_close"].dropna()
        got.index = got.index.astype(str)
        true.index = true.index.astype(str)
        common = got.index.intersection(true.index)
        assert len(common) > 500
        assert np.allclose(got[common], true[common], rtol=1e-6)


def test_detect_total_row_unit():
    df = pd.DataFrame({"dsl": list("aaabbbccc") * 10, "sno": [1, 2, 3] * 30, "v": [1.0, 2.0, 3.0] * 30})
    df["dsl"] = np.repeat([f"f{i}" for i in range(30)], 3)
    # make row 3 the sum of rows 1+2
    df.loc[df["sno"] == 3, "v"] = 3.0
    flag, cand = hm.detect_total_row(df, "sno", "v")
    assert flag and cand == 3
    df.loc[df["sno"] == 3, "v"] = 7.0
    assert hm.detect_total_row(df, "sno", "v")[0] is False


def test_wrong_staff_layout_is_caught(tmp_path):
    good = make_cfg(tmp_path)
    generate(good, n_per_year=400, years=[2023])               # real 10-item layout on disk
    hm.harmonise_year(good, 2023)                              # correct config works
    wrong = make_cfg(tmp_path, staff_layout={"default": 9, 2023: 9})
    with pytest.raises(hm.RecodeError):
        hm.harmonise_year(wrong, 2023)


def test_nic2():
    s5 = pd.Series([10711, 25111, 1111, 35101])
    out = hm.nic2_from(s5, None)
    assert out.tolist() == [10, 25, 0, 35]      # 01111 loses its leading zero: division 01, not 11
    assert hm.nic2_from(None, pd.Series([1071, 2511])).tolist() == [10, 25]


def test_multiplier_scaled_integers_fixed(tmp_path):
    cfg = make_cfg(tmp_path)
    generate(cfg, n_per_year=300, years=[2016])
    f = aio.list_block_files(cfg, 2016)["A"][0]
    a = pd.read_csv(f)
    a["mult"] = (a["mult"] * 1e8).round().astype("int64") * 1  # looks like unscaled integers
    a["mult"] = a["mult"] + 10**6 * 0
    a.to_csv(f, index=False)
    t, *_ = hm.harmonise_year(cfg, 2016)
    assert t["multiplier"].max() < 100
