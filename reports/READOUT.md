# Readout: two new inputs from bank transactions

**For:** product, risk and legal readers. **Data:** simulated. **Loans tested:** 4,453 requested June to September 2026.

## The finding

Two new inputs make the score better at telling good loans from bad ones. If lenders funded the safest 60% of requests, 7.4% of those loans would go bad instead of 8.9%.

## The two inputs

1. **Estimated monthly income.** We look for deposits that arrive on a regular rhythm from the same payer and add them up. Transfers between a member's own accounts, tax refunds, money from friends and cash advances are left out.
2. **Days below zero in the last 30 days.** We rebuild the member's daily balance and count the days it was negative.

## How sure we are

| | Result | Range the test supports |
|---|---|---|
| Improvement in ranking (AUC) | +0.051 | +0.034 to +0.076 |
| Bad rate at 60% approval | 8.9% to 7.4% | |

The inputs were built using only what was known before each request. They were tested on loans made after the loans used to build the model.

## What I would not trust yet

- **Members whose requests were never funded.** They are 45% of requests and we never saw how they would have repaid. The result holds for the kind of loan lenders already fund.
- **Income for members without regular pay.** For salaried members the estimate is usually within 2% of the truth. For gig workers it is off by about 18%.
- **Members with under 30 days of bank history.** The income estimate rests on very few deposits.
- **Fairness.** Estimated income differs between groups. Before launch it needs a fair-lending review alongside a search for inputs that rank as well with less disparity.

## What I would do next

Run the new score beside the current one on every request for four weeks without showing it to lenders, and compare the two on the loans that come due in that time.
