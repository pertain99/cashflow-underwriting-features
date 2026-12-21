# cashflow-underwriting-features

Turn raw bank transactions into credit-model inputs **as of the loan request date**, then test what each input adds.

Built for small-dollar, short-term lending to people with thin or no credit files, where a bureau score says little and bank data says a lot.

> All data is simulated by [`cashflow/simulate.py`](cashflow/simulate.py). No real customer, bank or lender data is used anywhere in this repository.

## What is here

| Path | What it does |
|---|---|
| [`cashflow/simulate.py`](cashflow/simulate.py) | Makes up a lending marketplace: 27,819 loan requests, 3.1 million bank transactions with messy descriptions, pending duplicates, second accounts, rows dated after the request, and two leakage columns |
| [`cashflow/categorize.py`](cashflow/categorize.py) | Ordered rules that map a free-text description to a category |
| [`cashflow/features.py`](cashflow/features.py) | 30 point-in-time inputs: income, pay cycle, balances rebuilt backwards, distress, obligations |
| [`cashflow/labels.py`](cashflow/labels.py) | The target, with loans that are too young to label kept apart |
| [`cashflow/metrics.py`](cashflow/metrics.py) | AUC, KS, bad rate by band, calibration, PSI, bootstrap intervals, adverse impact ratio, swap sets |
| [`analysis/feature_tests.py`](analysis/feature_tests.py) | Tests each input and writes [`reports/results.json`](reports/results.json) |
| [`notebooks/two_inputs.ipynb`](notebooks/two_inputs.ipynb) | A three-hour take-home, worked end to end: build two inputs, test them, say what not to trust |
| [`reports/READOUT.md`](reports/READOUT.md) | The one-page readout for a non-technical reader |
| [`tests/`](tests) | 17 tests, including the time-travel test that proves no feature uses the future |

## Results

Models are trained on loans requested before April 2026 (5,735 loans) and tested on loans requested June to September 2026 (4,453 loans, 13.2% bad). A loan is bad if it is not repaid within 30 days of its due date.

| Model | AUC | KS | Bad rate when approving the safest 60% |
|---|---|---|---|
| Legacy score shown to lenders | 0.688 | 0.28 | |
| Baseline: 3 coarse 90-day inputs | 0.661 | 0.23 | 8.9% |
| Baseline + all cash-flow inputs | **0.754** | **0.40** | **6.3%** |

The gain in AUC over the baseline is 0.093, with a 95% interval of 0.071 to 0.119 (paired bootstrap on the same test loans).

### What each input adds

Each group of inputs is added to the baseline on its own.

![What each input adds](docs/img/what_each_input_adds.png)

| Input | AUC gain | 95% interval | Verdict |
|---|---|---|---|
| Recent balance cushion | +0.062 | 0.043 to 0.084 | Keep |
| Estimated monthly income | +0.037 | 0.019 to 0.055 | Keep, with a confidence flag |
| Pay-cycle timing of the due date | +0.035 | 0.016 to 0.055 | Keep; missing for 30% (no regular pay found) |
| Days below zero, last 30 days | +0.034 | 0.018 to 0.048 | Keep |
| Cash-advance app stacking | +0.027 | 0.014 to 0.041 | Keep; depends on descriptor rules staying current |
| Fixed obligations to income | +0.026 | 0.008 to 0.042 | Keep |
| Income volatility | +0.022 | 0.004 to 0.039 | Keep; correlates with a protected group |
| Unusual recent expense | +0.004 | -0.008 to 0.016 | Not shown to help |
| Gambling share of spend | -0.003 | -0.012 to 0.005 | Not shown to help; drop |

Two inputs that sounded useful did nothing measurable. They stay out.

### Leaks make a model look far better than it is

The raw data has three planted traps. Each one inflates AUC on a random hold-out.

![Leakage](docs/img/leakage.png)

- **Transactions dated after the request.** A quarter of the rows in the file are on or after a request day, including the loan repayment itself.
- **Fields written after the outcome.** `collections_contacts` and `last_login_days_ago` are filled in when the data is extracted, not when the request is made.
- **Loans too young to label.** 1,961 funded loans are not yet 30 days past due. Treating an empty `repaid_at` as bad moves the bad rate from 12.6% to 14.5% and teaches the model the calendar.

[`tests/test_no_leakage.py`](tests/test_no_leakage.py) corrupts every row dated on or after the request and checks that no feature changes.

### How reliable is the income estimate

The simulator knows each borrower's true income, so the error can be measured. In real work the check would be against a verified sample.

![Income error](docs/img/income_error_by_pay_type.png)

| Pay pattern | Median error | 
|---|---|
| Weekly | 1.0% |
| Biweekly | 1.4% |
| Monthly | 2.5% |
| Semimonthly | 6.7% |
| Gig / irregular | 17.9% |

The estimate is within 10% of the truth for 77% of borrowers with steady income. Error triples when there are fewer than 30 days of history. The feature `income_confidence` carries this to the model and to anyone reading the score.

### What the test cannot say

- **Never-funded requests have no outcome.** They are 45% of requests. The simulator shows their true bad rate would have been 30%, against 13% for funded loans, and the model predicts 25% for them. A model trained only on funded loans is too optimistic about the people lenders turned away.
- **Better ranking moved approvals between groups.** At a 60% approval rate the adverse impact ratio for the synthetic protected group falls from 0.97 with the baseline to 0.88 with all inputs. Estimated income and income volatility drive most of it. That is a finding to take to compliance, not to hide.

## Run it

```bash
pip install -r requirements.txt
python -m cashflow.simulate --out data/raw      # about 20 seconds
python -m pytest -q                             # 17 tests
python -m analysis.feature_tests                # about 40 seconds
jupyter lab notebooks/two_inputs.ipynb
```

## Design choices

- **Same-day transactions are excluded.** Posting is incomplete on the day of the request, so a feature that uses them will differ between training and serving.
- **Cadence first, keywords second.** A deposit stream counts as income when it repeats on a weekly, biweekly or monthly rhythm with a stable amount. The word "payroll" only lowers the number of sightings needed from three to two.
- **A stream that stops is zero income, not average income.** If the next expected deposit is more than a quarter of a cycle late, the stream is dropped and `income_stopped` is set.
- **Balances are rebuilt backwards.** Banks give a current balance and a list of transactions. The balance on any earlier day is the current balance minus everything that posted since.
- **Transfers between the borrower's own accounts are removed** before income or spending is counted.
- **The protected-class label lives in its own table** and is never joined into the modelling data. It is used only to measure outcomes by group.
