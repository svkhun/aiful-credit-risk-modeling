"""
End-to-End Training and Blending Pipeline for Credit Risk Default Prediction.
Employs Stratified K-Fold CV, LightGBM, CatBoost, and Optimal Ensemble Weight Tuning.
"""
import sys
import os
import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from catboost import CatBoostClassifier

# Add parent directory to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from src.features.engineering import CreditFeatureEngineer
from src.data.make_dummy_data import generate_mock_credit_data

def rank01(x: np.ndarray) -> np.ndarray:
    """Min-max normalized fractional rank transformation."""
    r = pd.Series(x).rank(method="average")
    return (r - r.min()) / (r.max() - r.min() + 1e-12)

def train_and_evaluate(train_path: str = None, test_path: str = None, n_splits: int = 5, output_csv: str = "predictions.csv"):
    if train_path and os.path.exists(train_path):
        print(f"Loading training data from {train_path}...")
        train_raw = pd.read_csv(train_path)
    else:
        print("No training file provided or found. Generating synthetic mock data...")
        train_raw = generate_mock_credit_data(n_samples=2000, is_train=True)
        
    if test_path and os.path.exists(test_path):
        print(f"Loading test data from {test_path}...")
        test_raw = pd.read_csv(test_path)
    else:
        print("Generating synthetic test mock data...")
        test_raw = generate_mock_credit_data(n_samples=500, is_train=False)

    ID_COL = "ID"
    TARGET = "default_12month"
    
    # Feature Engineering
    fe = CreditFeatureEngineer(id_col=ID_COL, target_col=TARGET)
    train_proc, test_proc = fe.fit_transform(train_raw, test_raw)
    
    X = train_proc.drop(columns=[ID_COL, TARGET], errors='ignore')
    y = train_proc[TARGET].astype(int).values
    X_test = test_proc.drop(columns=[ID_COL, TARGET], errors='ignore')
    
    cat_cols = [c for c in X.columns if str(X[c].dtype) == 'category']
    cat_idx = [i for i, c in enumerate(X.columns) if c in cat_cols]
    
    print(f"\nEngineered Dataset Shape: {X.shape[1]} features ({len(cat_cols)} categoricals)")
    print(f"Class Imbalance: Default Rate = {np.mean(y):.2%}")
    
    # Stratified K-Fold
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    
    cat_oof = np.zeros(len(X))
    lgb_oof = np.zeros(len(X))
    cat_test_preds = np.zeros(len(X_test))
    lgb_test_preds = np.zeros(len(X_test))
    
    cat_params = {
        'iterations': 1500, 'learning_rate': 0.03, 'depth': 6, 'l2_leaf_reg': 5,
        'loss_function': 'Logloss', 'eval_metric': 'AUC', 'random_seed': 42,
        'od_type': 'Iter', 'od_wait': 150, 'bagging_temperature': 0.8, 'rsm': 0.9,
        'bootstrap_type': 'Bayesian', 'auto_class_weights': 'Balanced',
        'verbose': False, 'allow_writing_files': False
    }
    
    lgb_params = {
        'objective': 'binary', 'metric': 'auc', 'boosting_type': 'gbdt',
        'learning_rate': 0.02, 'num_leaves': 31, 'max_depth': -1,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 5,
        'scale_pos_weight': 10, 'verbosity': -1, 'n_jobs': -1, 'seed': 42
    }
    
    print(f"\n--- Running {n_splits}-Fold Cross-Validation ---")
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]
        
        # 1. CatBoost
        cb = CatBoostClassifier(**cat_params)
        cb.fit(X_tr, y_tr, eval_set=(X_va, y_va), cat_features=cat_idx, use_best_model=True)
        cat_oof[val_idx] = cb.predict_proba(X_va)[:, 1]
        cat_test_preds += cb.predict_proba(X_test)[:, 1] / n_splits
        
        # 2. LightGBM
        dtrain = lgb.Dataset(X_tr, label=y_tr, categorical_feature=cat_cols)
        dvalid = lgb.Dataset(X_va, label=y_va, reference=dtrain, categorical_feature=cat_cols)
        gbm = lgb.train(
            lgb_params, dtrain, num_boost_round=1500,
            valid_sets=[dvalid], callbacks=[lgb.early_stopping(150, verbose=False)]
        )
        lgb_oof[val_idx] = gbm.predict(X_va, num_iteration=gbm.best_iteration)
        lgb_test_preds += gbm.predict(X_test, num_iteration=gbm.best_iteration) / n_splits
        
        fold_cat_auc = roc_auc_score(y_va, cat_oof[val_idx])
        fold_lgb_auc = roc_auc_score(y_va, lgb_oof[val_idx])
        print(f"Fold {fold} | CatBoost AUC: {fold_cat_auc:.5f} | LightGBM AUC: {fold_lgb_auc:.5f}")
        
    overall_cat_auc = roc_auc_score(y, cat_oof)
    overall_lgb_auc = roc_auc_score(y, lgb_oof)
    print(f"\n>> Overall CatBoost OOF AUC : {overall_cat_auc:.5f}")
    print(f">> Overall LightGBM OOF AUC : {overall_lgb_auc:.5f}")
    
    # Grid search for optimal blend weights & space (probability vs rank)
    best_auc, best_w, use_rank = 0.0, 0.5, False
    for w in np.arange(0.0, 1.05, 0.05):
        # Probability space
        blend_prob = w * cat_oof + (1.0 - w) * lgb_oof
        auc_prob = roc_auc_score(y, blend_prob)
        if auc_prob > best_auc:
            best_auc, best_w, use_rank = auc_prob, w, False
            
        # Rank space
        blend_rank = w * rank01(cat_oof) + (1.0 - w) * rank01(lgb_oof)
        auc_rank = roc_auc_score(y, blend_rank)
        if auc_rank > best_auc:
            best_auc, best_w, use_rank = auc_rank, w, True
            
    print(f"\n=======================================================")
    print(f"[BEST] Ensemble OOF AUC: {best_auc:.5f}")
    print(f"   Optimal Weight : {best_w:.2f} CatBoost + {1.0 - best_w:.2f} LightGBM")
    print(f"   Ensemble Space : {'Normalized Rank' if use_rank else 'Calibrated Probability'}")
    print(f"=======================================================")
    
    if use_rank:
        final_test_preds = best_w * rank01(cat_test_preds) + (1.0 - best_w) * rank01(lgb_test_preds)
    else:
        final_test_preds = best_w * cat_test_preds + (1.0 - best_w) * lgb_test_preds
        
    submission = pd.DataFrame({
        ID_COL: test_raw[ID_COL],
        TARGET: np.clip(final_test_preds, 0.0, 1.0)
    })
    submission.to_csv(output_csv, index=False)
    print(f"\nSaved final predictions to {output_csv}")
    return best_auc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Credit Risk Model Training Pipeline")
    parser.add_argument("--train", type=str, default=None, help="Path to train CSV")
    parser.add_argument("--test", type=str, default=None, help="Path to test CSV")
    parser.add_argument("--folds", type=int, default=5, help="Number of CV folds")
    parser.add_argument("--output", type=str, default="submission_pipeline.csv", help="Output submission CSV path")
    args = parser.parse_args()
    
    train_and_evaluate(args.train, args.test, args.folds, args.output)
