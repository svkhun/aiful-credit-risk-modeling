"""
Synthetic Dummy Data Generator for Credit Risk Modeling Pipeline.
Generates safe, non-sensitive mock datasets adhering to the competition schema.
"""
import numpy as np
import pandas as pd

def generate_mock_credit_data(n_samples: int = 1000, is_train: bool = True, random_seed: int = 42) -> pd.DataFrame:
    np.random.seed(random_seed)
    
    data = {
        'ID': [f"CUST_{i:06d}" for i in range(1, n_samples + 1)],
        'pms_i_ymd': pd.date_range(start='2024-01-01', periods=n_samples, freq='h').strftime('%Y-%m-%d'),
        'date_of_birth': pd.to_datetime(np.random.choice(pd.date_range('1965-01-01', '2003-01-01'), size=n_samples)).strftime('%Y-%m-%d'),
        'c_monthly_salary': np.random.exponential(scale=35000, size=n_samples) + 15000,
        'r_additional_income': np.random.choice([0, 5000, 10000, 20000], size=n_samples, p=[0.6, 0.2, 0.15, 0.05]),
        'r_spouse_income': np.random.choice([0, 15000, 25000], size=n_samples, p=[0.7, 0.2, 0.1]),
        'c_number_of_working_year': np.random.randint(0, 30, size=n_samples),
        'r_expected_credit_limit': np.random.choice([50000, 100000, 250000, 500000], size=n_samples),
        'c_occupation': np.random.choice(['Officer', 'Engineer', 'Sales', 'Manager', 'Freelance', 'Business_Owner'], size=n_samples),
        'c_business_type': np.random.choice(['Banking', 'IT', 'Retail', 'Manufacturing', 'Services', 'Government'], size=n_samples),
        'Province': np.random.choice(['Bangkok', 'Nonthaburi', 'Chiang_Mai', 'Phuket', 'Chonburi', 'Khon_Kaen'], size=n_samples),
        
        # Balance columns for various credit products
        'Credit_Card_balance': np.random.exponential(scale=20000, size=n_samples),
        'Personal_Loan_balance': np.random.exponential(scale=50000, size=n_samples),
        'Mortgage_balance': np.random.exponential(scale=500000, size=n_samples),
        'Overdraft_balance': np.random.exponential(scale=10000, size=n_samples),
        'Automobile_installment_purchase_balance': np.random.exponential(scale=150000, size=n_samples),
        
        # Product counts
        'Credit_Card_count': np.random.randint(0, 5, size=n_samples),
        'Personal_Loan_count': np.random.randint(0, 3, size=n_samples),
        'Mortgage_count': np.random.randint(0, 2, size=n_samples),
        'Overdraft_count': np.random.randint(0, 2, size=n_samples),
        'Automobile_installment_purchase_count': np.random.randint(0, 2, size=n_samples),
        
        # Inquiries
        'inquiry_count_6m': np.random.poisson(lam=1.2, size=n_samples),
    }
    
    df = pd.DataFrame(data)
    
    if is_train:
        # Generate synthetic default probability correlated with high DTI & inquiries
        total_debt = df[['Credit_Card_balance', 'Personal_Loan_balance', 'Mortgage_balance']].sum(axis=1)
        total_income = df['c_monthly_salary'] + df['r_additional_income']
        dti = total_debt / (total_income + 1)
        
        log_odds = -3.0 + 0.005 * (dti) + 0.3 * df['inquiry_count_6m'] - 0.05 * df['c_number_of_working_year']
        probs = 1 / (1 + np.exp(-log_odds))
        df['default_12month'] = (np.random.rand(n_samples) < probs).astype(int)
        
    return df

if __name__ == "__main__":
    train_mock = generate_mock_credit_data(n_samples=1500, is_train=True)
    test_mock = generate_mock_credit_data(n_samples=500, is_train=False)
    
    train_mock.to_csv("mock_train.csv", index=False)
    test_mock.to_csv("mock_test.csv", index=False)
    print(f"Generated mock_train.csv ({train_mock.shape}) with default rate {train_mock['default_12month'].mean():.2%}")
    print(f"Generated mock_test.csv ({test_mock.shape})")
