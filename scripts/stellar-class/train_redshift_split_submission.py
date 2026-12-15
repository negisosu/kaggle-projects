from pathlib import Path

import numpy as np
import pandas as pd
from astropy.cosmology import Planck18 as COSMOLOGY
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train.csv"
TEST_PATH = BASE_DIR / "test.csv"
SUBMISSION_PATH = BASE_DIR / "submission.csv"

REDSHIFT_THRESHOLD = 0.40
LABELS = ["GALAXY", "QSO", "STAR"]


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create features: galaxy_population only from categories, plus color features."""
    X = df.drop(
        columns=["id", "class", "spectral_type"],
        errors="ignore",
    ).copy()

    X = pd.get_dummies(
        X,
        columns=["galaxy_population"],
        drop_first=False,
        dtype=int,
    )

    for col in ["galaxy_population_Blue_Cloud", "galaxy_population_Red_Sequence"]:
        if col not in X.columns:
            X[col] = 0

    bands = ["u", "g", "r", "i", "z"]
    X["u_g"] = X["u"] - X["g"]
    X["g_r"] = X["g"] - X["r"]
    X["r_i"] = X["r"] - X["i"]
    X["i_z"] = X["i"] - X["z"]
    X["u_r"] = X["u"] - X["r"]
    X["g_i"] = X["g"] - X["i"]
    X["r_z"] = X["r"] - X["z"]
    X["u_z"] = X["u"] - X["z"]
    X["mag_mean"] = X[bands].mean(axis=1)
    X["mag_std"] = X[bands].std(axis=1)
    X["mag_range"] = X[bands].max(axis=1) - X[bands].min(axis=1)

    redshift = X["redshift"].clip(lower=0)
    redshift_positive = X["redshift"].clip(lower=1e-6)
    X["redshift_log"] = np.log(redshift_positive)
    X["redshift_log1p"] = np.log1p(redshift)
    X["comoving_distance_mpc"] = COSMOLOGY.comoving_distance(redshift).value
    X["luminosity_distance_mpc"] = COSMOLOGY.luminosity_distance(redshift).value

    return X


def align_features(X: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    return X.reindex(columns=feature_columns, fill_value=0)


def build_model() -> XGBClassifier:
    return XGBClassifier(
        objective="multi:softprob",
        num_class=len(LABELS),
        n_estimators=300,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="mlogloss",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )


def build_lgbm_model() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=500,
        learning_rate=0.05,
        max_leaf_nodes=31,
        l2_regularization=0.0,
        random_state=42,
    )


def fit_redshift_split_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    label_encoder: LabelEncoder,
) -> tuple[
    XGBClassifier,
    XGBClassifier,
    HistGradientBoostingClassifier,
    HistGradientBoostingClassifier,
]:
    low_mask = X_train["redshift"] < REDSHIFT_THRESHOLD
    high_mask = ~low_mask

    model_low = build_model()
    model_high = build_model()
    lgbm_model_low = build_lgbm_model()
    lgbm_model_high = build_lgbm_model()

    y_low = label_encoder.transform(y_train.loc[low_mask])
    y_high = label_encoder.transform(y_train.loc[high_mask])

    model_low.fit(X_train.loc[low_mask], y_low)
    model_high.fit(X_train.loc[high_mask], y_high)
    lgbm_model_low.fit(X_train.loc[low_mask], y_low)
    lgbm_model_high.fit(X_train.loc[high_mask], y_high)

    return model_low, model_high, lgbm_model_low, lgbm_model_high


def predict_redshift_split(
    X: pd.DataFrame,
    model_low: XGBClassifier,
    model_high: XGBClassifier,
    lgbm_model_low: HistGradientBoostingClassifier,
    lgbm_model_high: HistGradientBoostingClassifier,
    label_encoder: LabelEncoder,
) -> np.ndarray:
    low_mask = X["redshift"] < REDSHIFT_THRESHOLD
    high_mask = ~low_mask
    pred = np.empty(len(X), dtype=object)

    if low_mask.any():
        proba_low = (
            model_low.predict_proba(X.loc[low_mask])
            + lgbm_model_low.predict_proba(X.loc[low_mask])
        ) / 2
        pred_low = proba_low.argmax(axis=1)
        pred[low_mask.to_numpy()] = label_encoder.inverse_transform(pred_low)

    if high_mask.any():
        proba_high = (
            model_high.predict_proba(X.loc[high_mask])
            + lgbm_model_high.predict_proba(X.loc[high_mask])
        ) / 2
        pred_high = proba_high.argmax(axis=1)
        pred[high_mask.to_numpy()] = label_encoder.inverse_transform(pred_high)

    return pred


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    X = make_features(train_df)
    y = train_df["class"]

    label_encoder = LabelEncoder()
    label_encoder.fit(LABELS)

    X_train, X_valid, y_train, y_valid = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model_low, model_high, lgbm_model_low, lgbm_model_high = fit_redshift_split_models(
        X_train,
        y_train,
        label_encoder,
    )
    valid_pred = predict_redshift_split(
        X_valid,
        model_low,
        model_high,
        lgbm_model_low,
        lgbm_model_high,
        label_encoder,
    )

    print("validation_accuracy:", accuracy_score(y_valid, valid_pred))
    print(classification_report(y_valid, valid_pred, labels=LABELS))

    (
        full_model_low,
        full_model_high,
        full_lgbm_model_low,
        full_lgbm_model_high,
    ) = fit_redshift_split_models(X, y, label_encoder)

    if not TEST_PATH.exists():
        raise FileNotFoundError(f"Prediction input not found: {TEST_PATH}")

    predict_df = pd.read_csv(TEST_PATH)
    X_predict = align_features(make_features(predict_df), X.columns.tolist())
    pred_class = predict_redshift_split(
        X_predict,
        full_model_low,
        full_model_high,
        full_lgbm_model_low,
        full_lgbm_model_high,
        label_encoder,
    )

    submission = pd.DataFrame(
        {
            "id": predict_df["id"],
            "class": pred_class,
        }
    )

    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"saved: {SUBMISSION_PATH}")

if __name__ == "__main__":
    main()
