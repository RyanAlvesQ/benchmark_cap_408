"""Testes das correlações de Pearson e de Spearman e da incerteza."""

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.correlation import (
    bootstrap_corr_ci,
    corr_by_group,
    effective_n,
    p_value,
    pair_series,
    pair_table,
    ref_table,
    vif,
)


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    n = 600
    a = rng.normal(size=n)
    return pd.DataFrame(
        {
            "a": a,
            "b": 2 * a + rng.normal(0, 0.1, n),  # quase linear com a
            "c": a**3 + rng.normal(0, 0.1, n),  # monotônica, não linear
            "d": rng.normal(size=n),  # independente
        }
    )


def test_pair_table_matches_scipy_and_is_sorted(frame):
    for method, func in (("pearson", stats.pearsonr), ("spearman", stats.spearmanr)):
        t = pair_table(frame, method)
        assert len(t) == 6 and t["coef"].abs().is_monotonic_decreasing
        row = t[(t["variável A"] == "a") & (t["variável B"] == "b")].iloc[0]
        assert row["coef"] == pytest.approx(func(frame["a"], frame["b"])[0])


def test_spearman_sees_monotonic_nonlinear_relation_better_than_pearson(frame):
    pear = pair_table(frame, "pearson").set_index(["variável A", "variável B"])["coef"]
    spear = pair_table(frame, "spearman").set_index(["variável A", "variável B"])["coef"]
    assert spear[("a", "c")] > pear[("a", "c")] + 0.05  # a³ é monotônica: ρ ≈ 1, r < 1


def test_effective_n_shrinks_for_persistent_series():
    rng = np.random.default_rng(1)
    white = rng.normal(size=2000)
    ar = np.zeros(2000)
    for i in range(1, 2000):  # AR(1) com φ = 0,9
        ar[i] = 0.9 * ar[i - 1] + rng.normal()
    assert effective_n(white, rng.normal(size=2000)) > 1500  # independentes: ~n
    assert effective_n(ar, ar + rng.normal(size=2000) * 0.1) < 400  # persistentes: bem menor que n
    assert p_value(0.3, 100) < p_value(0.3, 20)  # menos amostras efetivas, menos significância


def test_ref_table_orders_by_absolute_coefficient(frame):
    t = ref_table(frame, "a", "pearson")
    assert list(t.index)[:2] == ["b", "c"] and t.index[-1] == "d"
    assert {"coef", "n_efetivo", "p ajustado"} <= set(t.columns)


def test_block_bootstrap_interval_contains_estimate(frame):
    lo, hi = bootstrap_corr_ci(frame, "pearson", block_days=7, n_boot=200, seed=3)
    est = frame.corr()
    assert (lo <= est + 1e-9).all().all() and (est - 1e-9 <= hi).all().all()
    lo_s, hi_s = bootstrap_corr_ci(frame, "spearman", block_days=7, n_boot=200, seed=3)
    assert (lo_s <= hi_s + 1e-12).all().all()


def test_vif_flags_collinear_columns(frame):
    v = vif(frame)
    assert v["a"] > 5 and v["b"] > 5  # a e b são quase a mesma variável
    assert v["d"] < 1.5  # independente
    assert (v >= 1 - 1e-9).all()


def test_corr_by_group_returns_one_row_per_group(frame):
    groups = np.repeat([2020, 2021, 2022], 200)
    out = corr_by_group(frame, "a", groups, "pearson")
    assert out.shape == (3, 3) and set(out.columns) == {"b", "c", "d"}
    assert out["b"].min() > 0.9


def test_pair_series_labels_and_values(frame):
    s = pair_series(frame, "pearson")
    assert len(s) == 6 and "a × b" in s.index
    assert s["a × b"] == pytest.approx(frame["a"].corr(frame["b"]))
    assert not s.isna().any()
