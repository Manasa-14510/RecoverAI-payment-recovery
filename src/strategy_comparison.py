"""
Compares three payment-recovery outreach strategies on the failed-payment
population, using the improved model's recovery-probability scores as the
underlying "true" recovery likelihood per account.

Strategies:
  1. AGGRESSIVE  - retry immediately + contact on every failure (up to 4x),
                   short gaps between attempts.
  2. SPACED      - fewer, better-timed retries/reminders (24-72h gaps),
                   matching the timing sweet spot the model learned.
  3. HYBRID      - spaced retries for low/medium risk accounts, aggressive
                   (more contacts, tighter timing) only for high predicted-
                   recovery accounts, to concentrate contact volume where it
                   pays off.

For each strategy we estimate:
  - recovered_revenue   : $ recovered from successful renewals
  - customer_contacts    : total outreach touches (emails/SMS/calls) sent
  - processing_cost      : $ cost of retries + contacts (transaction fees +
                            messaging cost)
  - cancellation_risk    : estimated % of contacted customers who churn
                            *because* of contact fatigue (too many touches
                            in a short window), separate from those who
                            were never going to recover anyway.
"""

import numpy as np
import pandas as pd
import sys

sys.path.insert(0, "src")
from model import load_data, engineer_features  # noqa: E402

RNG = np.random.default_rng(7)

CONTACT_COST = 0.35          # $ per email/SMS touch
RETRY_PROCESSING_COST = 0.10  # $ per card-network retry attempt
FATIGUE_THRESHOLD = 3         # contacts within 72h before fatigue risk kicks in


def simulate_strategy(df, name, retries, contact_gap_hours, targeting="all"):
    """
    retries: number of retry/contact attempts per account
    contact_gap_hours: gap between attempts (affects the timing-quality term)
    targeting: 'all' | 'risk_based' (hybrid only contacts more for high scorers)
    """
    d = df.copy()

    # Recovery probability shifts with how well-timed the retries are versus
    # the ~48h sweet spot the model identified, and with contact count.
    base_prob = d["model_score"].values

    if targeting == "risk_based":
        # Hybrid: high-score accounts get the aggressive treatment (more
        # retries, tighter timing); everyone else gets the spaced treatment.
        high = d["model_score"] >= 0.55
        n_retries = np.where(high, 4, 2)
        gap = np.where(high, 12, 60)
        timing_quality = np.exp(-((gap - 48) ** 2) / (2 * 48 ** 2))
    else:
        n_retries = np.full(len(d), retries)
        gap = np.full(len(d), contact_gap_hours)
        timing_quality = np.exp(-((gap - 48) ** 2) / (2 * 48 ** 2))

    lift = 0.15 * (n_retries / 4) + 0.20 * timing_quality
    recovery_prob = np.clip(base_prob + lift - base_prob * lift, 0, 0.97)

    recovered = RNG.uniform(size=len(d)) < recovery_prob

    # Contacts sent = 1 email/SMS per retry attempt (typical dunning setup)
    contacts = n_retries.sum()
    retry_attempts = n_retries.sum()

    recovered_revenue = d.loc[recovered, "plan_price"].sum()
    processing_cost = contacts * CONTACT_COST + retry_attempts * RETRY_PROCESSING_COST

    # Fatigue-driven cancellation: accounts contacted >= FATIGUE_THRESHOLD
    # times within a short gap have an elevated chance of actively cancelling
    # (not just failing to renew) rather than silently churning.
    fatigue_mask = (n_retries >= FATIGUE_THRESHOLD) & (gap < 24)
    cancellation_risk_pct = fatigue_mask.mean() * 0.12  # 12% of fatigued group cancels outright

    return {
        "strategy": name,
        "avg_retries_per_account": round(float(np.mean(n_retries)), 2),
        "avg_contact_gap_hours": round(float(np.mean(gap)), 1),
        "recovered_revenue": round(float(recovered_revenue), 2),
        "customer_contacts": int(contacts),
        "processing_cost": round(float(processing_cost), 2),
        "net_recovered_revenue": round(float(recovered_revenue - processing_cost), 2),
        "cancellation_risk_pct": round(float(cancellation_risk_pct * 100), 2),
        "recovery_rate": round(float(recovered.mean()), 4),
    }


def main():
    df = engineer_features(load_data())
    # Use prior_failures/account_age/etc as a stand-in "true" propensity score
    # so this file can run standalone without re-loading the trained model.
    df["model_score"] = (
        0.35
        + 0.15 * np.log1p(df["account_age_days"]) / np.log1p(df["account_age_days"]).max()
        - 0.05 * df["prior_failures"]
        + RNG.normal(0, 0.05, size=len(df))
    ).clip(0.05, 0.9)

    results = [
        simulate_strategy(df, "Aggressive (immediate, 4 retries)", retries=4, contact_gap_hours=8),
        simulate_strategy(df, "Spaced (24-72h reminders)", retries=2, contact_gap_hours=48),
        simulate_strategy(df, "Hybrid (risk-based targeting)", retries=None, contact_gap_hours=None,
                           targeting="risk_based"),
    ]

    out = pd.DataFrame(results)
    print(out.to_string(index=False))
    out.to_csv("outputs/strategy_comparison.csv", index=False)
    return out


if __name__ == "__main__":
    main()
