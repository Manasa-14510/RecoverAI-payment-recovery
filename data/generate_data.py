"""
Generates a synthetic dataset of failed subscription/renewal payments.

Each row is one failed payment event. The label `recovered` indicates whether
the payment was eventually recovered (successful renewal) after retries.

Features are built so that account_age, prior_failures, retry_count, and
retry_timing all have a real (but noisy) relationship to recovery, mirroring
patterns typically seen in dunning/payment-recovery data:
  - Older accounts recover more often (loyalty / valid updated cards)
  - More prior failures -> lower recovery odds (repeat offenders, expired cards)
  - A moderate number of retries helps; too many retries within a short
    window hurts (card issuer soft-declines, customer fatigue)
  - Retry timing matters: retrying too fast after a decline recovers less
    than spacing retries out (payday effects, card-not-yet-updated)
"""

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 20000


def generate(n=N, seed=42):
    rng = np.random.default_rng(seed)

    account_age_days = rng.gamma(shape=2.0, scale=220, size=n).clip(1, 2500)
    prior_failures = rng.poisson(lam=0.9, size=n).clip(0, 8)
    retry_count = rng.integers(1, 5, size=n)  # retries attempted so far
    # avg hours between retry attempts
    retry_timing_hours = rng.gamma(shape=2.0, scale=20, size=n).clip(1, 240)

    plan_price = rng.choice([9.99, 14.99, 19.99, 29.99, 49.99], size=n,
                             p=[0.35, 0.25, 0.2, 0.12, 0.08])
    decline_code = rng.choice(
        ["insufficient_funds", "expired_card", "do_not_honor", "generic_decline", "fraud_suspected"],
        size=n, p=[0.38, 0.17, 0.22, 0.18, 0.05],
    )
    is_annual_plan = rng.choice([0, 1], size=n, p=[0.8, 0.2])
    tenure_months = (account_age_days / 30.44).round(1)

    # ---- latent recovery probability ----
    z = np.zeros(n)
    z += 0.85 * np.log1p(account_age_days / 30)          # older accounts recover more
    z -= 0.55 * prior_failures                            # repeat failures hurt
    z += 0.9 * np.where(retry_count <= 2, retry_count, 2 - 0.6 * (retry_count - 2))
    # timing: sweet spot ~24-72h between retries
    timing_penalty = -0.012 * (retry_timing_hours - 48) ** 2 / 48
    z += timing_penalty
    z += np.where(is_annual_plan == 1, 0.35, 0)            # annual subs slightly stickier
    decline_effect = pd.Series(decline_code).map({
        "insufficient_funds": 0.25,   # often self-resolves on payday
        "expired_card": -0.9,         # needs manual card update
        "do_not_honor": -0.2,
        "generic_decline": -0.1,
        "fraud_suspected": -1.6,
    }).values
    z += decline_effect
    z -= 0.004 * plan_price  # pricier plans slightly harder to recover
    z += rng.normal(0, 0.9, size=n)  # noise

    prob = 1 / (1 + np.exp(-(z - z.mean()) / z.std()))
    recovered = (rng.uniform(size=n) < prob).astype(int)

    df = pd.DataFrame({
        "account_age_days": account_age_days.round(0).astype(int),
        "tenure_months": tenure_months,
        "prior_failures": prior_failures,
        "retry_count": retry_count,
        "retry_timing_hours": retry_timing_hours.round(1),
        "plan_price": plan_price,
        "is_annual_plan": is_annual_plan,
        "decline_code": decline_code,
        "recovered": recovered,
    })
    return df


if __name__ == "__main__":
    df = generate()
    df.to_csv("data/payment_failures.csv", index=False)
    print(df.shape, df["recovered"].mean().round(3))
    print(df.head())
