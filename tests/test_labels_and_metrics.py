import numpy as np
import pandas as pd

from cashflow import metrics as M
from cashflow.categorize import categorise
from cashflow.labels import build_labels


def test_label_status():
    req = pd.DataFrame({
        "request_id": list("abcde"), "funded": [False, True, True, True, True],
        "due_date": pd.to_datetime([None, "2026-10-01", "2026-10-01", "2026-12-10", "2026-10-01"]),
        "repaid_at": pd.to_datetime([None, "2026-10-20", None, None, "2026-11-15"]),
    })
    lab = build_labels(req, "2026-12-15")
    assert list(lab["label_status"]) == ["unfunded", "good", "bad", "immature", "bad"]
    assert np.isnan(lab["bad"][0]) and np.isnan(lab["bad"][3])


def test_categoriser_ignores_reference_numbers():
    key, cat = categorise(pd.Series(["ACH DEP ACME STAFFING PAYROLL PPD ID:12345", "ACH DEP ACME STAFFING PAYROLL PPD ID:99",
                                     "BETKINGS WINNINGS PAYOUT", "OVERDRAFT FEE", "POS DEBIT COFFEE HUT #5"]))
    assert key[0] == key[1]
    assert list(cat) == ["payroll", "payroll", "gambling", "fee_overdraft", "card"]


def test_rank_metrics_on_a_perfect_and_a_useless_score():
    y = np.array([0] * 80 + [1] * 20)
    assert M.auc(y, y) == 1.0 and M.ks(y, y) == 1.0
    rng = np.random.default_rng(0)
    assert abs(M.auc(y, rng.random(100)) - 0.5) < 0.2


def test_psi_is_zero_for_the_same_sample_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert M.psi(x, x) < 1e-6
    assert M.psi(x, x + 1.0) > 0.25


def test_band_table_flags_a_band_out_of_order():
    score = np.repeat([55, 65, 75], 200)
    y = np.concatenate([np.repeat([1, 0], [60, 140]), np.repeat([1, 0], [20, 180]), np.repeat([1, 0], [40, 160])])
    t = M.band_table(y, score, [50, 60, 70, 80])
    assert list(t["out_of_order"]) == [False, False, True]


def test_swap_set_sizes_balance():
    rng = np.random.default_rng(1)
    y, a, b = rng.integers(0, 2, 1000), rng.random(1000), rng.random(1000)
    t = M.swap_set(y, a, b, 0.6).set_index("segment")
    assert t.loc["swap in", "loans"] == t.loc["swap out", "loans"]
