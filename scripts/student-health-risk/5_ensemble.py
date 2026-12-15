import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


# 固定パラメータ
RANDOM_STATE = 42
N_SPLITS = 5
WEIGHT_ALPHA = 0.25


def add_features(df):
    # 派生特徴量の追加
    df = df.copy()
    df["calorie_per_step"] = df["calorie_expenditure"] / (df["step_count"] + 1)
    df["calorie_per_exercise_min"] = df["calorie_expenditure"] / (
        df["exercise_duration"] + 1
    )
    df["steps_per_exercise_min"] = df["step_count"] / (df["exercise_duration"] + 1)
    df["sleep_gap_8h"] = (df["sleep_duration"] - 8).abs()
    return df


def preprocess_data(train, test):
    # 順序カテゴリの変換表
    ordinal_mappings = {
        "stress_level": {"low": 0, "medium": 1, "high": 2},
        "sleep_quality": {"poor": 0, "average": 1, "good": 2},
        "physical_activity_level": {"sedentary": 0, "moderate": 1, "active": 2},
        "smoking_alcohol": {"no": 0, "occasional": 1, "yes": 2},
    }

    # 派生特徴量の反映
    train = add_features(train)
    test = add_features(test)

    # 順序カテゴリの欠損フラグ化・数値化・中央値補完
    for col, mapping in ordinal_mappings.items():
        missing_col = f"{col}_missing"
        train[missing_col] = train[col].isna().astype(int)
        test[missing_col] = test[col].isna().astype(int)

        train[col] = train[col].map(mapping)
        test[col] = test[col].map(mapping)

        median_value = train[col].median()
        train[col] = train[col].fillna(median_value)
        test[col] = test[col].fillna(median_value)

    train["sleep_score"] = train["sleep_quality"] * train["sleep_duration"]
    test["sleep_score"] = test["sleep_quality"] * test["sleep_duration"]

    # 名義カテゴリの欠損カテゴリ化
    for col in ["diet_type", "gender"]:
        train[col] = train[col].fillna("Missing")
        test[col] = test[col].fillna("Missing")

    # 名義カテゴリのダミー変数化
    train = pd.get_dummies(train)
    test = pd.get_dummies(test)

    # index合わせ
    test = test.reindex(columns=train.columns, fill_value=0)

    # bool 列の整数化
    bool_cols = train.select_dtypes(include=["bool"]).columns
    train[bool_cols] = train[bool_cols].astype(int)
    test[bool_cols] = test[bool_cols].astype(int)

    return train, test


def build_models(num_classes, num_cols):
    # 数値列の中央値補完パイプ
    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="median", add_indicator=True),
                num_cols,
            )
        ],
        remainder="passthrough",
    )

    # アンサンブル対象モデル
    return {
        "xgb": Pipeline([
            ("preprocess", preprocess),
            (
                "clf",
                XGBClassifier(
                    objective="multi:softprob",
                    num_class=num_classes,
                    eval_metric="mlogloss",
                    n_estimators=1000,
                    learning_rate=0.03,
                    max_depth=6,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    tree_method="hist",
                ),
            ),
        ]),
        "lgbm": Pipeline([
            ("preprocess", preprocess),
            (
                "clf",
                LGBMClassifier(
                    objective="multiclass",
                    n_estimators=1000,
                    learning_rate=0.03,
                    num_leaves=31,
                    subsample=0.9,
                    colsample_bytree=0.9,
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                    verbose=-1,
                ),
            ),
        ]),
    }


def search_weights(oof_probas, y_encoded, label_encoder):
    # 探索対象クラスの特定
    model_names = list(oof_probas)
    fit_idx = label_encoder.transform(["fit"])[0]
    unhealthy_idx = label_encoder.transform(["unhealthy"])[0]

    # 最良重みの初期化
    best_score = -1
    best_model_weights = None
    best_class_weights = None

    # モデル重みとクラス重みの探索
    for xgb_weight in np.linspace(0, 1, 21):
        model_weights = {
            model_names[0]: xgb_weight,
            model_names[1]: 1 - xgb_weight,
        }
        ensemble_proba = sum(
            oof_probas[name] * weight for name, weight in model_weights.items()
        )

        for fit_weight in np.linspace(0.4, 1.4, 21):
            for unhealthy_weight in np.linspace(0.4, 1.4, 21):
                class_weights = np.ones(len(label_encoder.classes_))
                class_weights[fit_idx] = fit_weight
                class_weights[unhealthy_idx] = unhealthy_weight
                pred = np.argmax(ensemble_proba * class_weights, axis=1)
                score = f1_score(y_encoded, pred, average="macro")

                if score > best_score:
                    best_score = score
                    best_model_weights = model_weights.copy()
                    best_class_weights = class_weights.copy()

    return best_score, best_model_weights, best_class_weights


# データ読み込み
train_raw = pd.read_csv("./train.csv")
test_raw = pd.read_csv("./test.csv")
test_ids = test_raw["id"]

# 目的変数のラベル変換
y = train_raw["health_condition"]
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# 不要列の削除と前処理
train = train_raw.drop(columns=["id", "health_condition"])
test = test_raw.drop(columns=["id"])
train, test = preprocess_data(train, test)

# 数値列の定義
num_cols = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
    "calorie_per_step",
    "calorie_per_exercise_min",
    "steps_per_exercise_min",
    "sleep_gap_8h",
    "sleep_score",
]

# モデルと交差検証の準備
models = build_models(len(label_encoder.classes_), num_cols)
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# OOF・test 予測確率の格納先
oof_probas = {
    name: np.zeros((len(train), len(label_encoder.classes_)))
    for name in models
}
test_probas = {
    name: np.zeros((len(test), len(label_encoder.classes_)))
    for name in models
}

# モデル別の fold 学習
for name, model in models.items():
    print(f"Model: {name}", flush=True)
    for fold, (train_idx, valid_idx) in enumerate(skf.split(train, y_encoded), start=1):
        print(f"{name} Fold {fold}", flush=True)
        fold_model = clone(model)
        X_train, X_valid = train.iloc[train_idx], train.iloc[valid_idx]
        y_train, y_valid = y_encoded[train_idx], y_encoded[valid_idx]

        # クラス不均衡の重み付け
        sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
        sample_weight = sample_weight ** WEIGHT_ALPHA

        # fold モデルの学習
        fold_model.fit(X_train, y_train, clf__sample_weight=sample_weight)

        # 検証・test 予測確率の保存
        valid_proba = fold_model.predict_proba(X_valid)
        oof_probas[name][valid_idx] = valid_proba
        test_probas[name] += fold_model.predict_proba(test) / N_SPLITS

        # fold スコアの表示
        valid_pred = np.argmax(valid_proba, axis=1)
        print(
            f"{name} Fold {fold} F1 macro: "
            f"{f1_score(y_valid, valid_pred, average='macro'):.6f}",
            flush=True,
        )

    # モデル単体 OOF スコアの表示
    model_pred = np.argmax(oof_probas[name], axis=1)
    print(f"{name} OOF F1 macro: {f1_score(y_encoded, model_pred, average='macro')}")
    print(
        f"{name} OOF F1 weighted: "
        f"{f1_score(y_encoded, model_pred, average='weighted')}"
    )

# 最適重みの探索
best_score, best_model_weights, best_class_weights = search_weights(
    oof_probas,
    y_encoded,
    label_encoder,
)

# 最適重みによる OOF 予測
ensemble_oof_proba = sum(
    oof_probas[name] * weight for name, weight in best_model_weights.items()
)
ensemble_oof_pred = np.argmax(ensemble_oof_proba * best_class_weights, axis=1)

# 表示用ラベルの復元
y_labels = label_encoder.inverse_transform(y_encoded)
ensemble_oof_labels = label_encoder.inverse_transform(ensemble_oof_pred)

# 重みの表示用整形
model_weights_dict = {
    name: round(float(weight), 3) for name, weight in best_model_weights.items()
}
class_weights_dict = {
    label: round(float(weight), 3)
    for label, weight in zip(label_encoder.classes_, best_class_weights)
}

# アンサンブル OOF スコアの表示
print("Best ensemble OOF F1 macro:", best_score)
print("Best model weights:", model_weights_dict)
print("Best class weights:", class_weights_dict)
print(classification_report(y_labels, ensemble_oof_labels))
print("Ensemble OOF F1 weighted:", f1_score(y_encoded, ensemble_oof_pred, average="weighted"))

# test 最終予測
ensemble_test_proba = sum(
    test_probas[name] * weight for name, weight in best_model_weights.items()
)
test_pred = np.argmax(ensemble_test_proba * best_class_weights, axis=1)
test_pred_labels = label_encoder.inverse_transform(test_pred)

# 提出ファイル作成
submission = pd.DataFrame({
    "id": test_ids,
    "health_condition": test_pred_labels,
})
submission.to_csv("submittion_ensemble.csv", index=False)
print("Saved submittion_ensemble.csv")
