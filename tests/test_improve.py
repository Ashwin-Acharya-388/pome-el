import numpy as np
import pandas as pd

from asi_shapes import improve as imp
from asi_shapes.shapes import SHAPES


def test_fit_class_weights_never_hurts():
    rng = np.random.default_rng(0)
    y = rng.choice(4, size=3000, p=[0.1, 0.2, 0.3, 0.4])
    P = np.full((3000, 4), 0.1)
    P[np.arange(3000), y] += rng.uniform(0, 0.4, 3000)
    P[:, 3] += 0.25                      # biased toward the majority class
    P /= P.sum(1, keepdims=True)
    w = imp.fit_class_weights(P, y)
    assert w[0] == 0.0
    assert imp.macro_f1(y, (np.log(P) + w).argmax(1)) >= imp.macro_f1(y, P.argmax(1))


def test_shapes_from_shares_applies_frozen_rules():
    cut = pd.DataFrame({"lo": [0.7] * 4, "hi": [0.85] * 4, "chi": [0.2] * 4})
    bs = np.array([0.9, 0.8, 0.5, 0.9])
    cs = np.array([0.0, 0.0, 0.0, 0.5])
    got = [SHAPES[i] for i in imp.shapes_from_shares(bs, cs, cut, floor=0.1)]
    assert got == ["pyramid", "column", "diamond", "contract_hollow"]
    # floor beats a lower industry cut-off
    assert SHAPES[imp.shapes_from_shares(np.array([0.9]), np.array([0.08]), cut.iloc[:1], floor=0.1)[0]] == "pyramid"


def test_crossfit_uses_other_folds_only():
    fold = np.array([0, 0, 1, 1])
    seen = []
    out, _ = imp.crossfit(fold, lambda tr: (seen.append(tr.copy()), tr.sum())[1], lambda te, p: np.full(te.sum(), p))
    assert all((s == (fold != k)).all() for k, s in enumerate(seen))
    assert out.tolist() == [2, 2, 2, 2]
