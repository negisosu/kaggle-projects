import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier


# データ読み込み
train = pd.read_csv("./train.csv")
test = pd.read_csv("./test.csv")
test_ids = test["id"]

# 目的変数のラベル変換
y = train["health_condition"]
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# カテゴリ列の定義
category_columns = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
]

# 順序カテゴリの変換表
ordinal_mappings = {
    "stress_level": {"low": 0, "medium": 1, "high": 2},
    "sleep_quality": {"poor": 0, "average": 1, "good": 2},
    "physical_activity_level": {"sedentary": 0, "moderate": 1, "active": 2},
    "smoking_alcohol": {"no": 0, "occasional": 1, "yes": 2},
}

# 数値列の定義
num_cols = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

# 不要列の削除
train = train.drop(columns=["id", "health_condition"])
test = test.drop(columns=["id"])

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

# 名義カテゴリの欠損カテゴリ化
train["diet_type"] = train["diet_type"].fillna("Missing")
test["diet_type"] = test["diet_type"].fillna("Missing")
train["gender"] = train["gender"].fillna("Missing")
test["gender"] = test["gender"].fillna("Missing")

# one-hot encoding と列合わせ
train = pd.get_dummies(train)
test = pd.get_dummies(test)
test = test.reindex(columns=train.columns, fill_value=0)

# bool 列の整数化
bool_cols = train.select_dtypes(include=["bool"]).columns
train[bool_cols] = train[bool_cols].astype(int)
test[bool_cols] = test[bool_cols].astype(int)

# 数値列の欠損値を中央値で保管パイプ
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

# 前処理付き XGBoost モデル
model = Pipeline([
    (
        "preprocess",
        preprocess,
    ),
    (
        "clf",
        XGBClassifier(
            objective="multi:softprob",
            num_class=len(label_encoder.classes_),
            eval_metric="mlogloss",
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            tree_method="hist",
        ),
    ),
])

# クラス重みの弱め係数
WEIGHT_ALPHA = 0.25

# 交差検証と予測格納先
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
oof_pred = np.zeros(len(train), dtype=int)
oof_proba = np.zeros((len(train), len(label_encoder.classes_)))
test_proba = np.zeros((len(test), len(label_encoder.classes_)))

# fold ごとの学習と OOF 予測
for fold, (train_idx, valid_idx) in enumerate(skf.split(train, y_encoded), start=1):
    print(f"Fold {fold}", flush=True)
    fold_model = clone(model)
    X_train, X_valid = train.iloc[train_idx], train.iloc[valid_idx]
    y_train, y_valid = y_encoded[train_idx], y_encoded[valid_idx]

    # クラス不均衡の重み付け
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    sample_weight = sample_weight ** WEIGHT_ALPHA

    # fold モデルの学習
    fold_model.fit(X_train, y_train, clf__sample_weight=sample_weight)

    # 検証データの予測
    valid_proba = fold_model.predict_proba(X_valid)
    valid_pred = np.argmax(valid_proba, axis=1)
    oof_pred[valid_idx] = valid_pred
    oof_proba[valid_idx] = valid_proba

    # fold スコアの計算
    fold_macro = f1_score(y_valid, valid_pred, average="macro")
    fold_weighted = f1_score(y_valid, valid_pred, average="weighted")
    print(f"Fold {fold} F1 macro: {fold_macro:.6f}", flush=True)
    print(f"Fold {fold} F1 weighted: {fold_weighted:.6f}", flush=True)

    # test 予測確率の平均化
    test_proba += fold_model.predict_proba(test) / skf.n_splits

# OOF ラベルの復元
oof_pred_labels = label_encoder.inverse_transform(oof_pred)
y_labels = label_encoder.inverse_transform(y_encoded)

# OOF スコアの表示
print(classification_report(y_labels, oof_pred_labels))
print("OOF F1 macro:", f1_score(y_encoded, oof_pred, average="macro"))
print("OOF F1 weighted:", f1_score(y_encoded, oof_pred, average="weighted"))

# 確率重み探索の初期化
best_score = -1
best_weights = np.ones(len(label_encoder.classes_))
fit_idx = label_encoder.transform(["fit"])[0]
unhealthy_idx = label_encoder.transform(["unhealthy"])[0]

# fit・unhealthy の確率重み探索
for fit_weight in np.linspace(0.4, 1.4, 21):
    for unhealthy_weight in np.linspace(0.4, 1.4, 21):
        weights = np.ones(len(label_encoder.classes_))
        weights[fit_idx] = fit_weight
        weights[unhealthy_idx] = unhealthy_weight
        tuned_pred = np.argmax(oof_proba * weights, axis=1)
        score = f1_score(y_encoded, tuned_pred, average="macro")
        if score > best_score:
            best_score = score
            best_weights = weights

# 最適重みでの OOF 予測
tuned_oof_pred = np.argmax(oof_proba * best_weights, axis=1)
tuned_oof_pred_labels = label_encoder.inverse_transform(tuned_oof_pred)

# 最適重みの表示用整形
best_weights_dict = {
    label: round(float(weight), 3)
    for label, weight in zip(label_encoder.classes_, best_weights)
}

# 重み調整後スコアの表示
print("Sample weight alpha:", WEIGHT_ALPHA)
print("Best proba weights:", best_weights_dict)
print(classification_report(y_labels, tuned_oof_pred_labels))
print("Tuned OOF F1 macro:", f1_score(y_encoded, tuned_oof_pred, average="macro"))
print("Tuned OOF F1 weighted:", f1_score(y_encoded, tuned_oof_pred, average="weighted"))

# test 最終予測
test_pred = np.argmax(test_proba * best_weights, axis=1)
test_pred_labels = label_encoder.inverse_transform(test_pred)

# 提出ファイル作成
submission = pd.DataFrame({
    "id": test_ids,
    "health_condition": test_pred_labels,
})
submission.to_csv("submittion_xgboost.csv", index=False)
print("Saved submittion_xgboost.csv")
