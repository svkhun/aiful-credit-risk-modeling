"""
Feature Engineering and Preprocessing Pipeline for Credit Risk Modeling.
Extracts financial ratios, categorical micro-interactions, date features, and logarithmic transforms.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from typing import Tuple, List

class CreditFeatureEngineer:
    def __init__(self, id_col: str = "ID", target_col: str = "default_12month"):
        self.id_col = id_col
        self.target_col = target_col
        self.cat_cols: List[str] = []
        self.num_cols: List[str] = []
        self.label_encoders = {}
        
    def _clean_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df.columns = df.columns.str.strip().str.replace(r"\s+", "_", regex=True)
        return df

    def _clean_numeric_types(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        num_keywords = ['balance', 'amount', 'salary', 'income', 'limit', 'count', 'year', 'month', 'number', 'inquiry', 'enquiry']
        candidate_cols = [c for c in df.columns if any(k in c.lower() for k in num_keywords) and c != self.target_col]
        
        for col in candidate_cols:
            if df[col].dtype == 'object':
                df[col] = df[col].astype(str).str.replace(',', '', regex=False)
            df[col] = pd.to_numeric(df[col], errors='coerce')
        return df

    def _engineer_financial_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        
        # 1. Total Debt across product portfolios
        debt_cols = [c for c in df.columns if 'balance' in c.lower()]
        if debt_cols:
            df['Total_Debt'] = df[debt_cols].sum(axis=1, min_count=1).fillna(0)
        else:
            df['Total_Debt'] = 0.0

        # 2. Total Income aggregation
        income_cols = [c for c in ['c_monthly_salary', 'r_additional_income', 'r_spouse_income'] if c in df.columns]
        if income_cols:
            df['Total_Income'] = df[income_cols].sum(axis=1, min_count=1).fillna(0)
        else:
            df['Total_Income'] = 0.0

        # 3. Debt-to-Income (DTI)
        df['DTI'] = df['Total_Debt'] / (df['Total_Income'] + 1.0)

        # 4. Credit Utilization and Headroom
        if 'r_expected_credit_limit' in df.columns:
            df['Utilization'] = df['Total_Debt'] / (df['r_expected_credit_limit'] + 1.0)
            df['Unused_Credit'] = df['r_expected_credit_limit'] - df['Total_Debt']

        # 5. Demographics & Stability Ratios
        if 'date_of_birth' in df.columns:
            dob = pd.to_datetime(df['date_of_birth'], errors='coerce')
            age = 2025 - dob.dt.year
            df['Age'] = age.fillna(age.mean())
            if 'c_number_of_working_year' in df.columns:
                df['Stability_Ratio'] = df['c_number_of_working_year'] / (df['Age'] + 1.0)
                df['Working_Capital_Score'] = df['c_number_of_working_year'] * df['Total_Income']

        # 6. Average Balance per Account Type
        products = ['Overdraft', 'Personal_Loan', 'Mortgage', 'Credit_Card', 'Automobile_installment_purchase']
        for prod in products:
            bal_col = f"{prod}_balance"
            cnt_col = f"{prod}_count"
            if bal_col in df.columns and cnt_col in df.columns:
                df[f"Avg_{prod}_Bal"] = df[bal_col] / (df[cnt_col] + 1.0)

        # 7. Interaction Micro-Segments
        if 'c_occupation' in df.columns and 'Province' in df.columns:
            df['Occu_Province'] = df['c_occupation'].fillna('UNK').astype(str) + '_' + df['Province'].fillna('UNK').astype(str)

        if 'c_occupation' in df.columns and 'c_business_type' in df.columns:
            df['Occu_Biz'] = df['c_occupation'].fillna('UNK').astype(str) + '_' + df['c_business_type'].fillna('UNK').astype(str)

        return df

    def _extract_date_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        date_candidates = [c for c in df.columns if any(k in c.lower() for k in ['date', 'time', '_ymd', '_dt'])]
        
        for c in date_candidates:
            if c in df.columns and c != 'date_of_birth':
                s = pd.to_datetime(df[c], errors='coerce')
                df[f"{c}__year"] = s.dt.year.fillna(-1).astype(int)
                df[f"{c}__month"] = s.dt.month.fillna(-1).astype(int)
                df[f"{c}__weekday"] = s.dt.weekday.fillna(-1).astype(int)
                df = df.drop(columns=[c], errors='ignore')
                
        if 'date_of_birth' in df.columns:
            df = df.drop(columns=['date_of_birth'], errors='ignore')
            
        return df

    def fit_transform(self, train_df: pd.DataFrame, test_df: pd.DataFrame = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
        train_df = self._clean_columns(train_df)
        train_df = self._clean_numeric_types(train_df)
        train_df = self._engineer_financial_ratios(train_df)
        train_df = self._extract_date_features(train_df)

        if test_df is not None:
            test_df = self._clean_columns(test_df)
            test_df = self._clean_numeric_types(test_df)
            test_df = self._engineer_financial_ratios(test_df)
            test_df = self._extract_date_features(test_df)

        # Categorical Identification & Encoding
        self.cat_cols = [c for c in train_df.columns if (train_df[c].dtype == 'object' or str(train_df[c].dtype) == 'category') and c not in [self.id_col, self.target_col]]
        
        for c in self.cat_cols:
            lbl = LabelEncoder()
            if test_df is not None and c in test_df.columns:
                combined = pd.concat([train_df[c], test_df[c]], axis=0).astype(str).fillna('UNK')
            else:
                combined = train_df[c].astype(str).fillna('UNK')
            
            lbl.fit(combined)
            train_df[c] = lbl.transform(train_df[c].astype(str).fillna('UNK')).astype('category')
            if test_df is not None and c in test_df.columns:
                test_df[c] = lbl.transform(test_df[c].astype(str).fillna('UNK')).astype('category')
            self.label_encoders[c] = lbl

        # Log Transformations on Skewed Positives
        self.num_cols = [c for c in train_df.columns if c not in [self.id_col, self.target_col] + self.cat_cols]
        for c in self.num_cols:
            train_df[c] = pd.to_numeric(train_df[c], errors='coerce').fillna(0)
            train_df[f"LOG1P__{c}"] = np.log1p(train_df[c].clip(lower=0))
            
            if test_df is not None and c in test_df.columns:
                test_df[c] = pd.to_numeric(test_df[c], errors='coerce').fillna(0)
                test_df[f"LOG1P__{c}"] = np.log1p(test_df[c].clip(lower=0))

        return train_df, test_df
