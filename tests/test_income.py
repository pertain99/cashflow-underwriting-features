"""Hand-built bank histories with a known answer."""
import pandas as pd
import pytest

from cashflow.features import build_features

REQ_DAY = pd.Timestamp("2026-06-30")


def _run(rows, history_days=90, balance=500.0):
    tx = pd.DataFrame(rows, columns=["days_before", "amount", "description"])
    tx["posted_at"] = REQ_DAY - pd.to_timedelta(tx["days_before"], unit="D")
    tx["borrower_id"], tx["account_id"], tx["status"] = "B1", "B1-chk", "posted"
    tx["txn_id"] = [f"T{i}" for i in range(len(tx))]
    req = pd.DataFrame({"request_id": ["R1"], "borrower_id": ["B1"], "requested_at": [REQ_DAY + pd.Timedelta(hours=10)],
                        "amount": [150.0], "term_days": [14]})
    acc = pd.DataFrame({"request_id": ["R1"], "borrower_id": ["B1"], "account_id": ["B1-chk"],
                        "balance_at_pull": [balance], "history_days": [history_days]})
    return build_features(req, tx, acc).iloc[0]


BIWEEKLY = [(d, 1000.0, f"ACH DEP ACME STAFFING PAYROLL PPD ID:{d}") for d in (3, 17, 31, 45, 59, 73, 87)]


def test_biweekly_pay_is_annualised_correctly():
    f = _run(BIWEEKLY)
    assert f["est_monthly_income"] == pytest.approx(1000 * 30.44 / 14, rel=0.01)
    assert f["income_confidence"] == 2 and f["income_stopped"] == 0


def test_transfers_p2p_refunds_and_advances_are_not_income():
    noise = [(5, 400.0, "ONLINE TRANSFER FROM SAV ...4471"), (9, 80.0, "ZAPPAY FROM MARIA G"),
             (20, 1800.0, "IRS TREAS 310 TAX REF"), (6, 150.0, "ADVANCEPAL ADVANCE CREDIT"),
             (12, 90.0, "BETKINGS WINNINGS PAYOUT"), (2, 200.0, "COMMUNITY LOAN DISBURSEMENT")]
    assert _run(BIWEEKLY + noise)["est_monthly_income"] == pytest.approx(_run(BIWEEKLY)["est_monthly_income"])


def test_a_pay_stream_that_stopped_is_flagged_and_not_counted():
    stopped = [(d, 1000.0, f"ACH DEP ACME STAFFING PAYROLL PPD ID:{d}") for d in (31, 45, 59, 73, 87)]
    f = _run(stopped)
    assert f["income_stopped"] == 1 and f["est_monthly_income"] == 0


def test_gig_income_uses_the_last_30_days():
    gig = [(d, 60.0, f"RIDEHAIL DRIVER PAYOUT {d}") for d in range(1, 91, 2)]
    f = _run(gig)
    assert f["est_monthly_income"] == pytest.approx(15 * 60 * 30.44 / 30, rel=0.02)
    assert f["income_confidence"] == 1


def test_thin_file_scales_instead_of_reporting_a_low_income():
    recent = [(d, 60.0, f"RIDEHAIL DRIVER PAYOUT {d}") for d in range(1, 15, 2)]
    f = _run(recent, history_days=14)
    assert f["est_monthly_income"] == pytest.approx(7 * 60 * 30.44 / 14, rel=0.02)


def test_days_below_zero_counts_from_the_rebuilt_balance():
    old_pay = [(d, 1000.0, f"ACH DEP ACME STAFFING PAYROLL PPD ID:{d}") for d in (35, 49, 63, 77)]
    f = _run(old_pay + [(2, -700.0, "POS DEBIT VALUMART #1")], balance=-150.0)
    # -150 at the pull and the day before; +550 on every earlier day in the last 30
    assert f["days_negative_30d"] == 2
    assert f["min_balance_14d"] == -150.0
