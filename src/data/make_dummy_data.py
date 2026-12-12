"""Generate fictional records to exercise the credit risk pipeline locally."""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_mock_credit_data(
    n_samples: int = 1000, is_train: bool = True, random_seed: int = 42
) -> pd.DataFrame:
    # Separate streams and identifiers even when both calls use the default seed.
    rng = np.random.default_rng([random_seed, int(not is_train)])
    prefix = "TRAIN" if is_train else "TEST"
    birth_dates = pd.to_datetime(rng.choice(pd.date_range("1965-01-01", "2003-01-01"), n_samples))
    df = pd.DataFrame({
        "ID": [f"{prefix}_{i:06d}" for i in range(1, n_samples + 1)],
        "pms_i_ymd": pd.date_range("2024-01-01", periods=n_samples, freq="h").strftime("%Y-%m-%d"),
        "date_of_birth": birth_dates.strftime("%Y-%m-%d"),
        "c_monthly_salary": rng.exponential(35000, n_samples) + 15000,
        "r_additional_income": rng.choice([0, 5000, 10000, 20000], n_samples, p=[.6, .2, .15, .05]),
        "r_spouse_income": rng.choice([0, 15000, 25000], n_samples, p=[.7, .2, .1]),
        "c_number_of_working_year": rng.integers(0, np.minimum(30, 2024 - birth_dates.year - 18)),
        "r_expected_credit_limit": rng.choice([50000, 100000, 250000, 500000], n_samples),
        "c_occupation": rng.choice(["Officer", "Engineer", "Sales", "Manager", "Freelance", "Business_Owner"], n_samples),
        "c_business_type": rng.choice(["Banking", "IT", "Retail", "Manufacturing", "Services", "Government"], n_samples),
        "Province": rng.choice(["Bangkok", "Nonthaburi", "Chiang_Mai", "Phuket", "Chonburi", "Khon_Kaen"], n_samples),
        "inquiry_count_6m": rng.poisson(1.2, n_samples),
    })
    for product, scale, max_count in [
        ("Credit_Card", 20000, 4),
        ("Personal_Loan", 50000, 2),
        ("Mortgage", 500000, 1),
        ("Overdraft", 10000, 1),
        ("Automobile_installment_purchase", 150000, 1),
    ]:
        count = rng.integers(0, max_count + 1, n_samples)
        df[f"{product}_count"] = count
        df[f"{product}_balance"] = rng.exponential(scale, n_samples) * (count > 0)

    if is_train:
        # A deliberately simple simulation, unrelated to the competition labels.
        debt = df.filter(regex="_balance$").sum(axis=1)
        income = df["c_monthly_salary"] + df["r_additional_income"] + df["r_spouse_income"]
        log_odds = (
            -3.0 + 0.005 * debt / (income + 1)
            + 0.3 * df["inquiry_count_6m"] - 0.05 * df["c_number_of_working_year"]
        )
        df["default_12month"] = rng.binomial(1, 1 / (1 + np.exp(-log_odds)))

    # Include both genuine zeros and missing values for the preprocessing example.
    df.loc[rng.random(n_samples) < .08, "r_additional_income"] = np.nan
    df.loc[rng.random(n_samples) < .05, "c_occupation"] = None
    return df


def generate_mock_datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    return generate_mock_credit_data(1500), generate_mock_credit_data(500, is_train=False)


if __name__ == "__main__":
    train, test = generate_mock_datasets()
    paths = (Path("mock_train.csv"), Path("mock_test.csv"))
    if any(path.exists() for path in paths):
        raise SystemExit("Mock CSV already exists. Use a fresh directory to generate both files.")
    for frame, path in zip((train, test), paths):
        frame.to_csv(path, index=False, mode="x")
        print(f"Generated {path} ({len(frame)} rows)")
