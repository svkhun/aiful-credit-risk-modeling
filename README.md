#  AiHack Thailand 2025: Advanced Credit Risk & Long-Overdue Default Prediction

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Models: CatBoost | LightGBM | XGBoost](https://img.shields.io/badge/models-CatBoost%20%7C%20LightGBM%20%7C%20XGBoost-orange.svg)](https://github.com)
[![Metric: ROC--AUC](https://img.shields.io/badge/metric-ROC--AUC-success.svg)](https://en.wikipedia.org/wiki/Receiver_operating_characteristic)
[![Data Privacy: NDA Compliant](https://img.shields.io/badge/privacy-NDA%20Safe-red.svg)](#-confidentiality--data-privacy)

---

##  Executive Summary

Explore the ranking and ROC curve with ten fictional cases in the [Credit Risk Lab demo](https://svkhun.github.io/aiful-credit-risk-modeling/). The [editable website and local run instructions](web/README.md) and [offline HTML](docs/index.html) are included in this repository.

This repository encapsulates the end-to-end Machine Learning solution developed for **AiHack Thailand 2025** (Credit Risk Modeling Competition, December 2025). The core objective is predicting **12-Month Long-Overdue Debtors** (`default_12month`) across retail and commercial banking portfolios exhibiting extreme class imbalance (~8.3% default rate).

The solution combines **domain-driven financial ratio engineering**, **time-aware stratified validation**, **gradient boosting tree architectures (CatBoost, LightGBM, XGBoost)**, and an **out-of-fold rank/probability blending framework**, progressing from a baseline ROC-AUC of `0.633` to top-tier benchmark scores of `0.6533+`.

---

##  End-to-End System Architecture

```mermaid
flowchart TD
    subgraph Ingestion["1. Data Ingestion & Sanitization"]
        A[Multi-Source Credit Data] --> B[Numeric Coercion & Comma Stripping]
        B --> C[Missingness Indicators MISS__* & Log1p Transforms]
        B --> D[Temporal Decomposition Year / Month / Day / Cyclical]
    end

    subgraph FeatureEng["2. Financial Domain Feature Engineering"]
        E[Portfolio Balance Aggregation] --> H[Debt-to-Income DTI Ratio]
        F[Income Sources Aggregation] --> H
        G[Expected Credit Limit] --> I[Credit Utilization & Headroom]
        J[Date of Birth & Career Tenure] --> K[Stability Ratio & Working Capital]
        L[Occupation + Province / Biz Type] --> M[Micro-Segment Categorical Interactions]
    end

    subgraph Modeling["3. Stratified Modeling & CV Strategy"]
        N[Cohort-Aware 5-Fold Stratified CV] --> O1[CatBoost: Symmetric Trees + Bayesian Bagging]
        N --> O2[LightGBM: Leaf-Wise GBDT + scale_pos_weight]
        N --> O3[XGBoost / Stacking Meta-Learners]
    end

    subgraph Ensembling["4. Ensembling & Calibration"]
        O1 --> P[Out-Of-Fold OOF Predictions]
        O2 --> P
        O3 --> P
        P --> Q{Grid Optimization Space}
        Q -->|Probability Blend| R1[Calibrated Probabilities]
        Q -->|Rank Blend| R2[Min-Max Normalized Ranks]
        R1 --> S[Final Dual-Private Prediction Output]
        R2 --> S
    end

    Ingestion --> FeatureEng
    FeatureEng --> Modeling
    Modeling --> Ensembling
```

---

##  Technical Highlights & Engineering Decisions

### 1. Financial Domain Feature Engineering
Rather than relying purely on raw balance figures, financial credit risk signals were extracted using banking domain ratios:
* **Debt-to-Income Ratio (DTI)**: $\text{DTI} = \frac{\sum \text{Balances}}{\sum \text{Incomes} + 1.0}$ — capturing debt service burden.
* **Credit Utilization & Unused Headroom**: Measuring how close a borrower is to credit line exhaustion.
* **Working Stability Index**: Ratio of employment duration to debtor age $\left(\frac{\text{Tenure}}{\text{Age} + 1}\right)$, and tenure-weighted earnings.
* **Product-Specific Debt Density**: Normalized balance per active account for Mortgages, Personal Loans, Auto Loans, Credit Cards, and Overdraft facilities.
* **Micro-Segment Interactions (V26)**: Compound interactions between borrower occupation and geographic province (`Occupation_Province`) or business sector (`Occupation_BizType`) to uncover localized socio-economic risk clusters.

### 2. Robust Preprocessing & Skewness Mitigation
* **Logarithmic Transformation**: Continuous monetary metrics exhibiting heavy right-skew ($\text{skew} > 1.0$) were stabilized via $\log(1 + x)$ transformations.
* **Missing Value Flagging**: Explicit missingness indicators (`MISS__<feature>`) were retained to preserve the informative nature of unrecorded financial metrics.
* **Categorical Handling**: Label encoding mapped consistently across combined train/test sets with `"UNK"` fallbacks, fed natively to CatBoost and LightGBM categorical engines.

### 3. Leak-Free Validation Strategy
- **Time-Aware Stratified K-Fold:** Stratification conducted across both target label ($y$) and application cohorts (`y` × `cohort_month`) to prevent temporal target leakage and reflect real-world credit lifecycle drift.

---

##  Model Progression & Benchmark Performance

| Iteration / Milestone | Architecture & Strategy | Validation Strategy | OOF ROC-AUC | Key Additions |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Default GBDT / Random Forest | 5-Fold Stratified | `0.63300` | Raw feature set, basic imputations |
| **Qualifying Champion** | CatBoost Bayesian Sweep + Frequency Encoding | 3-Fold Stratified | `0.65080` | Fold-safe frequency encoding, log transforms |
| **Trinity Ensemble** | CatBoost + LightGBM + XGBoost | 5-Fold Stratified | `0.64420` | Stricter regularization, anti-overfitting |
| **Hybrid V10.1** | Dual CatBoost Profiles + Seed Averaging | 5-Fold Stratified | `0.65311` | Full financial ratio injection (DTI, Utilization) |
| **V13 "Twin-Turbo"** | CatBoost + LightGBM Blended | 5-Fold Stratified | `0.65333` | Rank vs. Prob blend grid search, early stopping |
| **V26 "Interaction"** | CatBoost + LightGBM + Categorical Crosses | 5-Fold Stratified | `0.65260` | Occupation $\times$ Geography micro-segmentation |
| **Production Final** | 5-Fold CatBoost + LightGBM Dual-File Pipeline | 5-Fold Stratified | **Champion** | Unified production pipeline for Private sets |

---

##  Business Insights & Decision Logic

```
   Low Default Risk (< 3%)        Moderate Risk (3% - 15%)         High Default Risk (> 15%)
[==========================|===================================|==============================]
  • Low DTI (< 0.3)          • Standard DTI (0.3 - 0.7)          • Severe DTI (> 0.8)
  • Stable Career (> 5 yrs)  • Mixed credit product usage        • Multiple Recent Inquiries
  • High Unused Limit        • Moderate utilization              • High Card & Overdraft Balances
  -> Auto-Approval           -> Standard Underwriting            -> Rejection / Stricter Collateral
```

1. **Leverage & DTI Inflection**: Borrowers crossing high DTI thresholds coupled with multi-facility overdraft usage exhibit non-linear spikes in 12-month default velocity.
2. **Employment Stability Buffer**: Longer working tenure significantly dampens default probabilities even in mid-tier income brackets.
3. **Inquiry Velocity as an Early Distress Indicator**: Elevated credit inquiry volume within short windows strongly correlates with unobserved liquidity crunches.

---

##  Repository Structure

```plaintext
AiHack/
├── .gitignore                      # Strict exclusion of confidential financial data
├── requirements.txt                # Production dependency specifications
├── README.md                       # Comprehensive portfolio & technical documentation
├── src/
│   ├── data/
│   │   └── make_dummy_data.py      # Synthetic NDA-safe mock data generator
│   ├── features/
│   │   └── engineering.py          # Modular financial ratio & interaction transformer
│   └── models/
│       └── train_pipeline.py       # Modular CV, CatBoost/LightGBM training & blend optimizer
├── AiHack_Code/                    # Iterative competition source scripts
│   ├── 065260.py                   # V26 Interaction Boost script
│   ├── private12.py                # Final dual-private evaluation pipeline
│   ├── check_private.py            # Prediction sanity & distribution validation
│   ├── pj/                         # Stacking and Trinity experiments
│   │   ├── stack.py                # Logistic Regression meta-model stacker
│   │   ├── rank_ensemble.py        # Rank averaging ensemble
│   │   └── stricter_trinity.py     # Regularized GBDT trio
│   └── sub/                        # Champion submissions (V10, V13 Twin-Turbo)
│       ├── hybrid_v10_fixed065311.py
│       └── sub_v13.py
└── AiHack_Qualifying/              # Qualifying round solutions (0.65080)
    ├── 0.65080/0.65080.py
    ├── OEIA1.py
    └── OEAI(0.65027).ipynb
```

---

##  Quickstart: Running the Pipeline with Mock Data

To reproduce the complete pipeline end-to-end without requiring confidential banking datasets, a synthetic data generator matching the schema has been integrated:

### 1. Environment Setup
```bash
git clone https://github.com/your-username/aihack-credit-risk.git
cd aihack-credit-risk
pip install -r requirements.txt
```

### 2. Generate Synthetic Benchmark Datasets
```bash
python src/data/make_dummy_data.py
```
*Outputs `mock_train.csv` (1,500 samples) and `mock_test.csv` (500 samples).*

### 3. Execute End-to-End Training & Ensembling
```bash
python src/models/train_pipeline.py --train mock_train.csv --test mock_test.csv --folds 5 --output submission_mock.csv
```

### 4. Running directly with Synthetic Fallback
Running without arguments automatically synthesizes data in-memory:
```bash
python src/models/train_pipeline.py
```

---

##  Confidentiality & Data Privacy

> [!IMPORTANT]
> All raw financial datasets, transaction histories, credit balance sheets, and customer identifying details (`.csv`, `.xlsx`, `.tsv`) provided during the **AiHack Thailand 2025** competition are strictly proprietary and governed by Non-Disclosure Agreements (NDA).
> 
> * **No raw or private data** is committed or stored in this repository.
> * All data ingestion scripts are protected via strict `.gitignore` rules.
> * Full functional testing is enabled through synthetic data generation (`src/data/make_dummy_data.py`).

---

##  Author & Acknowledgments
* **Competitor**: Sivakorn Khundilokrattaya
* **Competition**: AiHack Thailand 2025 (Credit Risk Long Overdue Debtor Prediction)
* **Team**: OEIA
