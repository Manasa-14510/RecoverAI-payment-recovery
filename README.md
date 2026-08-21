# Payment Recovery Model

Predicts which failed subscription/renewal payments are recoverable, so an
outreach team can prioritize a limited number of contacts (email/SMS/dunning
retries) toward the accounts most likely to convert if contacted and
compares three retry/reminder strategies on the resulting business trade-offs.

## What's here

- `data/generate_data.py` — generates a synthetic but realistic dataset of
  20,000 failed payment events, with account age, prior failure count, retry
  count, retry timing, decline reason, plan price, and whether the payment
  was eventually recovered.
- `src/model.py` — trains a **baseline** model (Logistic Regression on
  account age + retry count only — what most teams start with) and an
  **improved** model (Gradient Boosting on the full feature set: prior
  failures, retry timing, decline code, plan type, plus engineered
  interaction terms), then compares recall **at a fixed outreach capacity**
  (same number of accounts contacted) so the comparison isolates ranking
  quality rather than just lowering a threshold.
- `src/strategy_comparison.py` — simulates three retry/reminder strategies
  (Aggressive, Spaced, Hybrid risk-based) and estimates recovered revenue,
  customer contacts, processing cost, and contact-fatigue cancellation risk
  for each.

## Results (this run)

At a fixed outreach capacity (~56% of failed payments contacted):

| Model | Recall @ capacity | AUC |
|---|---|---|
| Baseline (age + retry count) | 62.8% | 0.598 |
| Improved (full features + tuning) | 70.3% | 0.692 |

The improved model recovers ~7.5 more points of recall for the *same* number
of outreach contacts — i.e. the team catches more recoverable payments
without increasing headcount or messaging volume.

Top drivers in the improved model: account age, retries-per-day-of-age,
retry timing, prior-failure rate, and decline reason (expired card and
suspected fraud both sharply lower recovery odds).

### Strategy comparison

| Strategy | Retries | Contacts | Recovered revenue | Processing cost | Net revenue | Cancellation risk |
|---|---|---|---|---|---|---|
| Aggressive (immediate, 4x) | 4 | 80,000 | $219.6K | $36.0K | $183.6K | 12.0% |
| Spaced (24-72h) | 2 | 40,000 | $217.6K | $18.0K | $199.6K | 0.0% |
| Hybrid (risk-based) | ~2 | 40,730 | $216.0K | $18.3K | $197.7K | 0.2% |

Aggressive retries recover slightly more gross revenue but cost 2x as much
per dollar recovered and carry real cancellation risk from contact fatigue.
Spaced retries are the most capital-efficient. Hybrid gets close to Spaced's
efficiency while concentrating the extra contact volume on the accounts
most likely to actually convert.

## Running it

```bash
pip install -r requirements.txt
python data/generate_data.py
python src/model.py
python src/strategy_comparison.py
```

Outputs land in `outputs/`: `model_results.json`, `feature_importance.csv`,
`strategy_comparison.csv`.

## Notes

This uses a synthetic dataset built to reflect realistic failed-payment
dynamics (older accounts recover more, repeat failures hurt, timing has a
sweet spot, expired-card/fraud declines are harder to recover) not real
production data. It's a self-contained reproduction of the modeling and
analysis approach, meant to be run and inspected end to end.
