"""Test each cash-flow input: what it adds, how steady it is, how reliable, and who it affects.

Run:  python -m analysis.feature_tests
Writes reports/results.json and the figures in docs/img/.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cashflow import metrics as M  # noqa: E402
from cashflow.features import BASELINE, CASHFLOW, build_features  # noqa: E402
from cashflow.labels import build_labels  # noqa: E402

warnings.filterwarnings("ignore")
AS_OF = "2026-12-15"
TRAIN_END, TEST_START, TEST_END = "2026-04-01", "2026-06-01", "2026-10-01"
RAW, IMG, REP = Path("data/raw"), Path("docs/img"), Path("reports")
INK, BLUE, ORANGE, GREY = "#1f2933", "#2b6cb0", "#c05621", "#9aa5b1"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK, "ytick.color": INK, "figure.dpi": 130, "savefig.bbox": "tight"})

# candidate inputs, each tested as a group of columns added to the baseline
CANDIDATES = {
    "estimated monthly income": ["est_monthly_income", "amount_to_income", "income_confidence"],
    "pay-cycle timing of due date": ["due_days_after_payday", "days_since_income"],
    "income volatility": ["weekly_income_cv", "income_periodic_share", "irregular_income_trend"],
    "recent balance cushion": ["avg_balance_14d", "min_balance_14d", "cushion_after_loan", "balance_trend"],
    "days below zero (30d)": ["days_negative_30d", "overdraft_fees_30d"],
    "cash-advance app stacking": ["advance_apps_60d", "advance_txns_30d", "advance_repaid_30d"],
    "fixed obligations to income": ["obligations_to_income", "bnpl_txns_30d", "rent_overdue"],
    "gambling share of spend": ["gambling_share_90d"],
    "unusual recent expense": ["largest_debit_10d"],
}


def fit_predict(X, y, train, cols, seed=0):
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=40,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, random_state=seed)
    m.fit(X.loc[train, cols], y[train])
    return m.predict_proba(X[cols])[:, 1]


def load():
    t = {p.stem: pd.read_parquet(p) for p in RAW.glob("*.parquet")}
    req = t["requests"]
    X = build_features(req, t["transactions"], t["accounts"])
    lab = build_labels(req, AS_OF)
    return t, req, X, lab


def leakage_demo(t, req, X, lab, y, labelled):
    """Three ways the future gets into a training table, and what each does to AUC."""
    tx = t["transactions"]
    j = tx.merge(req[["borrower_id", "request_id", "requested_at"]], on="borrower_id")
    after = j[(j["posted_at"] >= j["requested_at"].dt.normalize()) &
              (j["posted_at"] < j["requested_at"].dt.normalize() + pd.Timedelta(days=30))]
    naive = pd.DataFrame(index=req["request_id"])
    naive["repayment_rows"] = after[after["description"].str.contains("LOAN REPAYMENT")].groupby("request_id").size()
    naive["deposits_whole_file"] = j[j["amount"] > 0].groupby("request_id")["amount"].sum()
    naive["fees_after_request"] = after[after["description"].str.contains("FEE")].groupby("request_id").size()
    naive = naive.fillna(0).reset_index(drop=True)
    leaky = pd.concat([X[BASELINE], naive, req[["collections_contacts", "last_login_days_ago"]]], axis=1)

    rng = np.random.default_rng(0)
    idx = np.flatnonzero(labelled)
    is_train = np.zeros(len(y), bool)
    is_train[rng.choice(idx, int(0.7 * len(idx)), replace=False)] = True
    is_test = labelled & ~is_train
    rows = {}
    for name, cols in {
        "baseline inputs only": BASELINE,
        "+ transactions dated after the request": BASELINE + list(naive.columns),
        "+ fields written after the outcome": BASELINE + ["collections_contacts", "last_login_days_ago"],
        "all leaks together": list(leaky.columns),
    }.items():
        p = fit_predict(leaky, y, is_train, cols)
        rows[name] = round(M.auc(y[is_test], p[is_test]), 3)
    # an immature loan has an empty repaid_at: label it bad and the model learns the calendar
    y_wrong = np.where(req["funded"] & req["repaid_at"].isna(), 1.0, np.where(req["funded"], 0.0, np.nan))
    wrong_rate = float(np.nanmean(y_wrong))
    return {"auc_random_split": rows, "bad_rate_if_empty_repaid_at_means_bad": round(wrong_rate, 3),
            "bad_rate_correct": round(float(np.nanmean(y)), 3),
            "immature_loans": int((lab["label_status"] == "immature").sum())}


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    REP.mkdir(exist_ok=True)
    t, req, X, lab = load()
    y = lab["bad"].to_numpy()
    labelled = ~np.isnan(y)
    d = req["requested_at"]
    train = labelled & (d < TRAIN_END).to_numpy()
    test = labelled & ((d >= TEST_START) & (d < TEST_END)).to_numpy()
    grp = req["borrower_id"].map(t["audit"].set_index("borrower_id")["group"]).to_numpy()
    oracle = t["oracle"]
    res = {"rows": {"requests": len(req), "transactions": len(t["transactions"]), "train": int(train.sum()),
                    "test": int(test.sum())},
           "label_counts": lab["label_status"].value_counts().to_dict(),
           "bad_rate": {"train": round(float(y[train].mean()), 4), "test": round(float(y[test].mean()), 4)}}

    res["leakage"] = leakage_demo(t, req, X, lab, y, labelled)

    # ------------------------------------------------------------ what each input adds
    p_base = fit_predict(X, y, train, BASELINE)
    p_full = fit_predict(X, y, train, CASHFLOW + BASELINE)
    yt = y[test]
    res["models"] = {
        "legacy score": {"auc": M.auc(yt, -req["score_at_request"][test]), "ks": M.ks(yt, -req["score_at_request"][test])},
        "baseline (3 inputs)": {"auc": M.auc(yt, p_base[test]), "ks": M.ks(yt, p_base[test])},
        "all cash-flow inputs": {"auc": M.auc(yt, p_full[test]), "ks": M.ks(yt, p_full[test])},
    }
    res["full_vs_baseline"] = M.paired_bootstrap_diff(M.auc, yt, p_full[test], p_base[test], 500)
    rows = []
    for name, cols in CANDIDATES.items():
        p = fit_predict(X, y, train, BASELINE + cols)
        gain = M.paired_bootstrap_diff(M.auc, yt, p[test], p_base[test], 300)
        cut = lambda q: np.quantile(q[test], 0.6)
        rows.append({
            "input": name, "auc_gain": gain["diff"], "low": gain["low"], "high": gain["high"],
            "bad_rate_at_60pct_approval": M.bad_rate_at_approval(yt, p[test], 0.6),
            "psi_train_to_test": max(M.psi(X.loc[train, c], X.loc[test, c]) for c in cols),
            "missing_share": float(X.loc[test, cols[0]].isna().mean()),
            "group_smd": M.standardized_mean_difference(X[cols[0]], grp),
            "air_at_60pct": M.adverse_impact_ratio(p[test] <= cut(p), grp[test]),
        })
    ab = pd.DataFrame(rows).sort_values("auc_gain", ascending=False)
    ab.to_csv(REP / "feature_tests.csv", index=False)
    res["baseline_bad_rate_at_60pct_approval"] = M.bad_rate_at_approval(yt, p_base[test], 0.6)
    res["baseline_air_at_60pct"] = M.adverse_impact_ratio(p_base[test] <= np.quantile(p_base[test], 0.6), grp[test])
    res["full_air_at_60pct"] = M.adverse_impact_ratio(p_full[test] <= np.quantile(p_full[test], 0.6), grp[test])
    res["full_bad_rate_at_60pct_approval"] = M.bad_rate_at_approval(yt, p_full[test], 0.6)
    res["ablation"] = ab.round(4).to_dict("records")

    # ------------------------------------------------------------ reliability of the income estimate
    est, true = X["est_monthly_income"].to_numpy(), oracle["true_monthly_income"].to_numpy()
    steady = ~oracle["income_shock"].to_numpy()
    ape = np.abs(est - true) / true
    rel = (pd.DataFrame({"pay_type": oracle["pay_type"], "ape": ape, "conf": X["income_confidence"],
                         "hist": pd.cut(X["history_days"], [0, 30, 60, 90], labels=["14-30d", "31-60d", "61-90d"])})[steady])
    res["income_error_by_pay_type"] = rel.groupby("pay_type")["ape"].median().round(3).to_dict()
    res["income_error_by_history"] = rel.groupby("hist", observed=True)["ape"].median().round(3).to_dict()
    res["income_error_by_confidence"] = rel.groupby("conf")["ape"].median().round(3).to_dict()
    res["income_within_10pct"] = round(float((rel["ape"] < 0.10).mean()), 3)

    # ------------------------------------------------------------ the people we could not score: never funded
    all_bad = oracle["would_be_bad"].to_numpy().astype(float)
    te_all = ((d >= TEST_START) & (d < TEST_END)).to_numpy()
    unf = te_all & ~req["funded"].to_numpy()
    res["never_funded"] = {
        "share_of_requests": round(float((~req["funded"]).mean()), 3),
        "auc_gain_on_funded": res["full_vs_baseline"]["diff"],
        "auc_gain_on_all_applicants_oracle": M.auc(all_bad[te_all], p_full[te_all]) - M.auc(all_bad[te_all], p_base[te_all]),
        "predicted_bad_rate_unfunded": float(p_full[unf].mean()),
        "true_bad_rate_unfunded_oracle": float(all_bad[unf].mean()),
        "true_bad_rate_funded": float(yt.mean()),
    }

    # ------------------------------------------------------------ stability by quarter
    q = d.dt.to_period("Q").astype(str)
    ref = X[train]
    stab = {c: {k: round(M.psi(ref[c], X.loc[(q == k).to_numpy(), c]), 3) for k in sorted(q.unique())}
            for c in ["est_monthly_income", "weekly_income_cv", "days_negative_30d", "advance_apps_60d", "avg_balance_14d"]}
    res["psi_by_quarter"] = stab

    (REP / "results.json").write_text(json.dumps(res, indent=2, default=float))

    # ------------------------------------------------------------ figures
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    a = ab.iloc[::-1]
    ax.errorbar(a["auc_gain"], a["input"], xerr=[a["auc_gain"] - a["low"], a["high"] - a["auc_gain"]], fmt="o",
                color=BLUE, ecolor=GREY, capsize=3)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Gain in out-of-time AUC when added to the 3-input baseline (95% interval)")
    ax.set_title("What each input adds", loc="left", fontweight="bold")
    fig.savefig(IMG / "what_each_input_adds.png")

    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    lk = res["leakage"]["auc_random_split"]
    ax.barh(list(lk)[::-1], list(lk.values())[::-1], color=[ORANGE, ORANGE, ORANGE, BLUE])
    for i, v in enumerate(list(lk.values())[::-1]):
        ax.text(v + 0.005, i, f"{v:.2f}", va="center")
    ax.set_xlim(0.5, 1.05)
    ax.set_xlabel("AUC on a random hold-out")
    ax.set_title("Leaks make a model look far better than it is", loc="left", fontweight="bold")
    fig.savefig(IMG / "leakage.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    order = ["weekly", "biweekly", "monthly", "semimonthly", "gig"]
    ax.boxplot([np.clip(rel.loc[rel["pay_type"] == k, "ape"], 0, 1) for k in order], tick_labels=order, showfliers=False,
               medianprops={"color": ORANGE}, boxprops={"color": BLUE}, whiskerprops={"color": GREY}, capprops={"color": GREY})
    ax.set_ylabel("Absolute error as a share of true income")
    ax.set_title("Income estimate: tight for regular pay, loose for gig pay", loc="left", fontweight="bold")
    fig.savefig(IMG / "income_error_by_pay_type.png")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for p, lab_, c in [(p_base, "baseline (3 inputs)", GREY), (p_full, "all cash-flow inputs", BLUE)]:
        dec = pd.qcut(pd.Series(p[test]).rank(method="first"), 10, labels=False)
        ax.plot(range(1, 11), pd.Series(yt).groupby(dec.to_numpy()).mean().to_numpy(), marker="o", color=c, label=lab_)
    ax.set_xlabel("Risk decile (1 = safest)")
    ax.set_ylabel("Observed bad rate")
    ax.set_xticks(range(1, 11))
    ax.legend(frameon=False)
    ax.set_title("Bad rate by risk decile, out-of-time loans", loc="left", fontweight="bold")
    fig.savefig(IMG / "bad_rate_by_decile.png")
    print(json.dumps({k: res[k] for k in ["models", "full_vs_baseline", "leakage", "never_funded"]}, indent=1, default=float))
    print(ab.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
