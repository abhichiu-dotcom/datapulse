"""Built-in demonstration data. It is synthetic, seeded and labelled as synthetic in the product.

Outcomes come from a known random process with noise, so models can find real signal in the
data without the result being hardcoded anywhere.
"""

import numpy as np
import pandas as pd

from .ingest import tidy

DEMOS = {
    "retention": {
        "name": "Subscriber retention",
        "description": "2,400 subscribers of a fictional streaming service, with duplicates, gaps and messy labels left in on purpose. Synthetic data.",
        "good_for": "Cleaning, exploring and predicting who cancels",
        "target": "churned",
    },
    "bikes": {
        "name": "City bike rentals",
        "description": "Three years of daily rentals with weather for a fictional bike-share scheme. Synthetic data.",
        "good_for": "Regression and forecasting",
        "target": "rentals",
    },
}


def retention(n: int = 2400, seed: int = 7) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    today = pd.Timestamp("2026-06-30")
    tenure = np.clip(g.gamma(1.7, 11, n), 0.5, 72).round(1)
    plan = g.choice(["Basic", "Standard", "Premium"], n, p=[0.42, 0.38, 0.20])
    contract = np.where(g.random(n) < 0.32 + 0.004 * tenure, "Annual", "Monthly")
    fee = np.select([plan == "Basic", plan == "Standard"], [8.99, 13.99], 19.99) * np.where(
        contract == "Annual", 0.85, 1
    )
    fee = (fee + g.normal(0, 0.8, n)).round(2)
    hours = np.clip(g.lognormal(1.55 + 0.25 * (plan == "Premium"), 0.65, n), 0, 60).round(1)
    logins = g.poisson(np.clip(2.2 * hours + 2, 0, 80))
    tickets = g.poisson(0.7 + 0.5 * (plan == "Basic"))
    satisfaction = np.clip(np.round(4.1 - 0.45 * tickets + 0.04 * hours + g.normal(0, 0.7, n)), 1, 5)
    autopay = g.random(n) < 0.35 + 0.3 * (contract == "Annual")
    region = g.choice(["North", "South", "East", "West"], n, p=[0.3, 0.26, 0.24, 0.2])
    channel = g.choice(["Search", "Referral", "Social", "Partner"], n, p=[0.38, 0.22, 0.28, 0.12])
    z = (
        0.55
        - 1.25 * (contract == "Annual")
        - 0.040 * tenure
        - 0.62 * np.log1p(hours)
        + 0.42 * tickets
        - 0.35 * (satisfaction - 3.5)
        - 0.45 * autopay
        + 0.35 * (channel == "Social")
        - 0.4 * (channel == "Referral")
        + 0.05 * (fee - 12)
    )
    churned = g.random(n) < 1 / (1 + np.exp(-z))
    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in g.permutation(n)],
            "signup_date": (today - pd.to_timedelta((tenure * 30.44).round(), unit="D")).strftime("%Y-%m-%d"),
            "region": region,
            "plan": plan,
            "contract": contract,
            "tenure_months": tenure,
            "monthly_fee": fee,
            "weekly_hours": hours,
            "logins_30d": logins,
            "support_tickets": tickets,
            "satisfaction": satisfaction,
            "autopay": np.where(autopay, "yes", "no"),
            "channel": channel,
            "churned": np.where(churned, "yes", "no"),
        }
    ).astype({"plan": object, "channel": object})
    # Realistic mess for the cleaning step.
    df.loc[g.random(n) < 0.11, "satisfaction"] = np.nan
    df.loc[g.random(n) < 0.04, "weekly_hours"] = np.nan
    df.loc[g.random(n) < 0.03, "channel"] = None
    messy = g.random(n) < 0.05
    df.loc[messy, "plan"] = [
        v.upper() if g.random() < 0.5 else f"{v.lower()} " for v in df.loc[messy, "plan"]
    ]
    slip = g.choice(n, 9, replace=False)
    df.loc[slip, "monthly_fee"] = (df.loc[slip, "monthly_fee"] * 100).round(2)  # decimal-point slips
    return (
        pd.concat([df, df.sample(38, random_state=seed)])
        .sample(frac=1, random_state=seed)
        .reset_index(drop=True)
    )


def bikes(seed: int = 11) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    d = pd.date_range("2023-07-01", "2026-06-30", freq="D")
    n = len(d)
    t = np.arange(n)
    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + g.normal(0, 2.6)
    temp = (12 - 13 * np.cos(2 * np.pi * (d.dayofyear.to_numpy() - 20) / 365.25) + noise).round(1)
    rain = np.where(g.random(n) < 0.29, g.gamma(1.1, 5.5, n), 0).round(1)
    wind = np.clip(g.gamma(6, 2.6, n), 1, None).round(1)
    humidity = np.clip(
        58 + 1.1 * np.minimum(rain, 20) - 0.35 * (temp - 12) + g.normal(0, 9, n), 15, 100
    ).round()
    weekend = d.dayofweek >= 5
    holiday = (
        pd.Series(d.strftime("%m-%d")).isin(["01-01", "07-04", "12-25", "12-26", "11-11", "05-01"]).to_numpy()
    )
    base = 820 + 0.42 * t + 46 * np.clip(temp, -5, 27) - 34 * np.clip(temp - 27, 0, None)
    level = (
        base
        * np.where(weekend, 0.84, 1.0)
        * np.where(holiday, 0.62, 1)
        * np.exp(-0.034 * rain)
        * (1 - 0.007 * wind)
    )
    rentals = np.clip(level * g.normal(1, 0.075, n), 40, None).round().astype(int)
    df = pd.DataFrame(
        {
            "date": d.strftime("%Y-%m-%d"),
            "temperature_c": temp,
            "rain_mm": rain,
            "wind_kmh": wind,
            "humidity_pct": humidity,
            "day_type": np.where(holiday, "Holiday", np.where(weekend, "Weekend", "Weekday")),
            "rentals": rentals,
        }
    )
    df.loc[g.random(n) < 0.02, "humidity_pct"] = np.nan
    return df


def load(key: str) -> pd.DataFrame:
    return tidy({"retention": retention, "bikes": bikes}[key]())
