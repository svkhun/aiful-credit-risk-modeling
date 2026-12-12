"""Row-wise features and fold-specific categorical vocabularies."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    names = df.columns.str.strip().str.replace(r"\s+", "_", regex=True)
    if names.has_duplicates:
        raise ValueError("Column names must be unique after whitespace normalization.")
    return df.set_axis(names, axis=1)


class CreditFeatureEngineer:
    """Return predictors only. Learn categories on training rows before transforming other splits."""

    def __init__(self, id_col: str = "ID", target_col: str = "default_12month"):
        self.id_col = id_col
        self.target_col = target_col
        self.cat_cols: list[str] = []
        self.num_cols: list[str] = []
        self.categories: dict[str, pd.CategoricalDtype] = {}

    @staticmethod
    def _numeric(series: pd.Series) -> pd.Series:
        if not is_numeric_dtype(series):
            series = series.astype("string").str.replace(",", "", regex=False)
        return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)

    @staticmethod
    def _engineer_financial_ratios(df: pd.DataFrame) -> None:
        debt = [c for c in df if "balance" in c.lower()]
        income = [c for c in ("c_monthly_salary", "r_additional_income", "r_spouse_income") if c in df]
        df["Total_Debt"] = df[debt].sum(axis=1, min_count=1)
        df["Total_Income"] = df[income].sum(axis=1, min_count=1)
        df["DTI"] = df["Total_Debt"] / (df["Total_Income"] + 1.0)

        if "r_expected_credit_limit" in df:
            df["Utilization"] = df["Total_Debt"] / (df["r_expected_credit_limit"] + 1.0)
            df["Unused_Credit"] = df["r_expected_credit_limit"] - df["Total_Debt"]

        if "date_of_birth" in df and "pms_i_ymd" in df:
            birth, applied = df["date_of_birth"], df["pms_i_ymd"]
            before_birthday = applied.dt.month * 100 + applied.dt.day < birth.dt.month * 100 + birth.dt.day
            age = applied.dt.year - birth.dt.year - before_birthday.astype(int)
            df["Age"] = age.where(age >= 0)
            if "c_number_of_working_year" in df:
                df["Stability_Ratio"] = df["c_number_of_working_year"] / (df["Age"] + 1)
                df["Working_Capital_Score"] = df["c_number_of_working_year"] * df["Total_Income"]

        for product in ("Overdraft", "Personal_Loan", "Mortgage", "Credit_Card", "Automobile_installment_purchase"):
            balance, count = f"{product}_balance", f"{product}_count"
            if balance in df and count in df:
                df[f"Avg_{product}_Bal"] = df[balance] / df[count].where(df[count] > 0)

        for field, feature in [("Province", "Occu_Province"), ("c_business_type", "Occu_Biz")]:
            if "c_occupation" in df and field in df:
                df[feature] = df["c_occupation"].astype("string") + "_" + df[field].astype("string")

    def _prepare(self, frame: pd.DataFrame) -> pd.DataFrame:
        df = clean_columns(frame).drop(columns=[self.id_col, self.target_col], errors="ignore")
        numeric_keys = ("balance", "amount", "salary", "income", "limit", "count",
                        "year", "month", "number", "inquiry", "enquiry")
        dates = []
        for col in df:
            name = col.lower()
            if name.startswith("date_") or name.endswith(("_date", "_ymd", "_dt", "_time")):
                df[col] = pd.to_datetime(df[col].astype("string"), errors="coerce", format="mixed")
                dates.append(col)
            elif any(key in name for key in numeric_keys):
                df[col] = self._numeric(df[col])

        # Flag the original fields before imputation. Never aggregate the flags as balances.
        flags = df.isna().astype("int8").add_prefix("MISS__")
        self._engineer_financial_ratios(df)
        for col in dates:
            date = df.pop(col)
            if col != "date_of_birth":
                df[f"{col}__year"] = date.dt.year
                df[f"{col}__month"] = date.dt.month
                df[f"{col}__weekday"] = date.dt.day_of_week
        return pd.concat([df, flags], axis=1, verify_integrity=True)

    def _fit_categories(self, features: pd.DataFrame) -> None:
        self.cat_cols = [c for c in features if not is_numeric_dtype(features[c])]
        self.num_cols = [c for c in features if c not in self.cat_cols and not c.startswith("MISS__")]
        self.categories = {}
        for col in self.cat_cols:
            values = features[col].astype("string").dropna().unique().tolist()
            self.categories[col] = pd.CategoricalDtype(categories=sorted(set(values) | {"UNK"}))
        self.columns = features.columns

    def _encode(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.columns.symmetric_difference(df.columns).empty:
            raise ValueError("Feature columns differ from the training columns.")
        df = df.reindex(columns=self.columns)
        for col, dtype in self.categories.items():
            values = df[col].astype("string")
            df[col] = values.where(values.isin(dtype.categories), "UNK").astype(dtype)
        for col in self.num_cols:
            df[col] = self._numeric(df[col]).fillna(0)
        logs = np.log1p(df[self.num_cols].clip(lower=0)).add_prefix("LOG1P__")
        return pd.concat([df, logs], axis=1, verify_integrity=True)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        return self._encode(self._prepare(frame))

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame | None = None):
        features = self._prepare(train_df)
        self._fit_categories(features)
        train = self._encode(features)
        test = self.transform(test_df) if test_df is not None else None
        return train, test
