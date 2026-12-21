"""The time-travel test: nothing dated on or after the request may move a feature."""
import numpy as np
import pandas as pd

from cashflow.features import build_features


def _future_mask(t):
    req = t["requests"][["borrower_id", "requested_at"]].copy()
    req["req_day"] = req["requested_at"].dt.normalize()
    j = t["transactions"][["txn_id", "borrower_id", "posted_at"]].merge(req, on="borrower_id")
    # a row is "past" for some request of this borrower if it posted before that request day
    j["past"] = j["posted_at"] < j["req_day"]
    past_for_any = j.groupby("txn_id")["past"].any()
    return ~t["transactions"]["txn_id"].map(past_for_any).to_numpy()


def test_future_rows_exist_in_the_raw_file(small):
    assert _future_mask(small).sum() > 1000, "the simulator should plant rows dated after the request"


def test_corrupting_the_future_changes_nothing(small):
    tx = small["transactions"].copy()
    future = _future_mask(small)
    tx.loc[future, "amount"] = tx.loc[future, "amount"] * 1000 + 7
    tx.loc[future, "description"] = "ACH DEP ACME STAFFING PAYROLL PPD ID:1"
    again = build_features(small["requests"], tx, small["accounts"])
    pd.testing.assert_frame_equal(small["features"], again)


def test_dropping_the_future_changes_nothing(small):
    tx = small["transactions"][~_future_mask(small)]
    again = build_features(small["requests"], tx, small["accounts"])
    pd.testing.assert_frame_equal(small["features"], again)


def test_pending_rows_are_ignored(small):
    tx = small["transactions"].copy()
    pend = (tx["status"] == "pending").to_numpy()
    assert pend.sum() > 0
    tx.loc[pend, "amount"] = -99999.0
    again = build_features(small["requests"], tx, small["accounts"])
    pd.testing.assert_frame_equal(small["features"], again)


def test_rebuilt_balance_matches_the_pull(small):
    f = small["features"]
    assert np.allclose(f["balance_at_pull"], small["accounts"]["balance_at_pull"])
    assert (f["min_balance_14d"] <= f["avg_balance_14d"] + 1e-6).all()
