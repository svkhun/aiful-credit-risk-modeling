"""Train two classifiers and compare OOF score and rank blends."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.make_dummy_data import generate_mock_datasets
from src.features.engineering import CreditFeatureEngineer, clean_columns

ID_COL = "ID"
TARGET = "default_12month"
SEED = 42


def load_data(train_path, test_path):
    if train_path is None and test_path is None:
        print("Using synthetic data. Metrics describe this example only.")
        return generate_mock_datasets()
    if not train_path or not test_path:
        raise ValueError("Provide both --train and --test, or omit both for synthetic data.")
    # Read IDs as strings so leading zeros survive the round trip.
    return tuple(clean_columns(pd.read_csv(path, dtype={ID_COL: "string"}))
                 for path in (train_path, test_path))


def validate_data(train: pd.DataFrame, test: pd.DataFrame, n_splits: int) -> np.ndarray:
    for name, frame in (("train", train), ("test", test)):
        if frame.empty or ID_COL not in frame:
            raise ValueError(f"{name} must contain rows and an ID column.")
        ids = frame[ID_COL].astype("string").str.strip()
        if ids.isna().any() or ids.eq("").any() or ids.duplicated().any():
            raise ValueError(f"{name} IDs must be nonempty and unique.")
    if TARGET not in train or TARGET in test:
        raise ValueError(f"Only the training CSV must contain {TARGET}.")
    if len(test.columns) < 2 or set(train.columns) - {TARGET} != set(test.columns):
        raise ValueError("Train and test must contain the same predictor columns.")
    y = pd.to_numeric(train[TARGET], errors="coerce")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"{TARGET} must contain both 0 and 1 and no other values.")
    if n_splits < 2 or y.value_counts().min() < n_splits:
        raise ValueError("Use at least two folds and at least one example per class per fold.")
    return y.to_numpy(dtype=int)


def train_fold(train, valid, test, y_train, y_valid, iterations):
    features = CreditFeatureEngineer()
    x_train, x_valid = features.fit_transform(train, valid)
    x_test = features.transform(test)
    cat = CatBoostClassifier(
        iterations=iterations, learning_rate=0.03, depth=6, l2_leaf_reg=5,
        loss_function="Logloss", eval_metric="AUC", random_seed=SEED,
        od_type="Iter", od_wait=150, bagging_temperature=0.8, rsm=0.9,
        bootstrap_type="Bayesian", auto_class_weights="Balanced",
        verbose=False, allow_writing_files=False, thread_count=4,
    )
    cat.fit(x_train, y_train, eval_set=(x_valid, y_valid),
            cat_features=features.cat_cols, use_best_model=True)

    params = {
        "objective": "binary", "metric": "auc", "learning_rate": 0.02,
        "num_leaves": 31, "feature_fraction": 0.8, "bagging_fraction": 0.8,
        "bagging_freq": 5, "scale_pos_weight": 10, "verbosity": -1,
        "num_threads": 4, "seed": SEED, "deterministic": True, "force_col_wise": True,
    }
    dtrain = lgb.Dataset(x_train, label=y_train, categorical_feature=features.cat_cols)
    dvalid = dtrain.create_valid(x_valid, label=y_valid)
    gbm = lgb.train(
        params, dtrain, num_boost_round=iterations,
        valid_sets=[dvalid], callbacks=[lgb.early_stopping(150, verbose=False)],
    )

    def predict(frame):
        return np.column_stack((cat.predict_proba(frame)[:, 1], gbm.predict(frame)))

    return predict(x_valid), predict(x_test)


def cross_validate(train, test, y, n_splits, iterations):
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof = np.empty((len(train), 2))
    scores = np.zeros((len(test), 2))
    for fold, (fit, valid) in enumerate(splitter.split(train, y), 1):
        oof[valid], fold_scores = train_fold(
            train.iloc[fit], train.iloc[valid], test, y[fit], y[valid], iterations
        )
        scores += fold_scores / n_splits
        print(f"Fold {fold} | CatBoost AUC {roc_auc_score(y[valid], oof[valid, 0]):.5f}"
              f" | LightGBM AUC {roc_auc_score(y[valid], oof[valid, 1]):.5f}")
    return oof, scores


def rank01(x: np.ndarray) -> np.ndarray:
    """Use the average rank for ties and one zero for each item in a constant batch."""
    ranks = pd.Series(x).rank(method="average").to_numpy()
    span = np.ptp(ranks)
    return (ranks - ranks.min()) / span if span else np.zeros_like(ranks)


@dataclass(frozen=True)
class Blend:
    weight: float
    use_rank: bool

    def combine(self, cat: np.ndarray, lgbm: np.ndarray) -> np.ndarray:
        # Ignore floating-point noise in ties, as in the browser demo.
        return np.round(self.weight * cat + (1 - self.weight) * lgbm, 12)

    def predict(self, scores: np.ndarray) -> np.ndarray:
        cat, lgbm = scores.T
        if self.use_rank:
            return self.combine(rank01(cat), rank01(lgbm))
        return self.combine(cat, lgbm)


def select_blend(y, oof) -> tuple[float, Blend]:
    cat, lgbm = oof.T
    best_auc, best = -1.0, None
    for use_rank, left, right in ((False, cat, lgbm), (True, rank01(cat), rank01(lgbm))):
        for step in range(21):
            spec = Blend(step / 20, use_rank)
            auc = roc_auc_score(y, spec.combine(left, right))
            if auc > best_auc:
                best_auc, best = auc, spec
    return best_auc, best


def train_and_evaluate(train_path=None, test_path=None, n_splits: int = 5,
                       output_csv="predictions.csv", iterations: int = 1500) -> float:
    train, test = load_data(train_path, test_path)
    y = validate_data(train, test, n_splits)
    if iterations < 1:
        raise ValueError("Iterations must be positive.")
    if Path(output_csv).exists():
        raise FileExistsError(f"{output_csv} already exists. Choose another --output path.")
    print(f"Rows: {len(train)} train, {len(test)} test | Positive rate {y.mean():.2%}")
    oof, scores = cross_validate(train, test, y, n_splits, iterations)
    for name, predictions in zip(("CatBoost", "LightGBM"), oof.T):
        print(f"{name} OOF ROC-AUC {roc_auc_score(y, predictions):.5f}")

    auc, blend = select_blend(y, oof)
    mode = "normalized rank" if blend.use_rank else "uncalibrated model score"
    print(f"Selected OOF ROC-AUC {auc:.5f} (used for tuning)")
    print(f"Blend by {mode}: CatBoost {blend.weight:.0%}, LightGBM {1 - blend.weight:.0%}")
    submission = pd.DataFrame({ID_COL: test[ID_COL], TARGET: blend.predict(scores)})
    submission.to_csv(output_csv, index=False, mode="x")
    print(f"Saved {len(submission)} ranking scores to {output_csv}")
    return auc


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", help="Labeled training CSV")
    parser.add_argument("--test", help="Unlabeled test CSV")
    parser.add_argument("--folds", type=int, default=5, help="Stratified folds (default 5)")
    parser.add_argument("--iterations", type=int, default=1500, help="Maximum rounds per model")
    parser.add_argument("--output", default="submission_pipeline.csv", help="New CSV for ranking scores")
    args = parser.parse_args()
    try:
        train_and_evaluate(args.train, args.test, args.folds, args.output, args.iterations)
    except (ValueError, OSError) as error:
        parser.error(str(error))
