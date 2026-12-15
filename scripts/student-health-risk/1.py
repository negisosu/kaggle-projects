import pandas as pd
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score, classification_report

# ファイル読み込み
train = pd.read_csv(f"./train.csv")
test = pd.read_csv(f"./test.csv")
test_ids = test["id"]

# 目的変数
y = train["health_condition"]

# カテゴリ変数
category_columns = [
    "diet_type", # 順序なし
    "stress_level", # 順序あり
    "sleep_quality", # 順序あり
    "physical_activity_level", # 順序あり
    "smoking_alcohol", # 順序あり
]

# 順序があるカテゴリ変数
ordinal_mappings = {
    "stress_level": {
        "low": 0,
        "medium": 1,
        "high": 2,
    },
    "sleep_quality": {
        "poor": 0,
        "average": 1,
        "good": 2,
    },
    "physical_activity_level": {
        "sedentary": 0,
        "moderate": 1,
        "active": 2,
    },
    "smoking_alcohol": {
        "no": 0,
        "occasional": 1,
        "yes": 2,
    },
}

# 数値変数
num_cols = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

# 不要な変数の削除
train = train.drop(columns=["id", "health_condition", "gender"])
test = test.drop(columns=["id", "gender"])

# # カテゴリ変数の値を確認
# for col in category_columns:
#     print(f"{col}: {train[col].unique()}")

# 順序カテゴリは数値化し、欠損値は中央値で補完しつつ欠損フラグを追加
for col, mapping in ordinal_mappings.items():
    missing_col = f"{col}_missing"
    train[missing_col] = train[col].isna().astype(int)
    test[missing_col] = test[col].isna().astype(int)

    train[col] = train[col].map(mapping)
    test[col] = test[col].map(mapping)

    median_value = train[col].median()
    train[col] = train[col].fillna(median_value)
    test[col] = test[col].fillna(median_value)

# 順序なしカテゴリは欠損値をカテゴリとして扱う
train["diet_type"] = train["diet_type"].fillna("Missing")
test["diet_type"] = test["diet_type"].fillna("Missing")

# 欠損値がなくなった変数等をダミー変数化
train = pd.get_dummies(train)
test = pd.get_dummies(test)

# train/testでダミー変数の列を揃える
test = test.reindex(columns=train.columns, fill_value=0)

# True/Falseの値を0/1に変換
bool_cols = train.select_dtypes(include=["bool"]).columns
train[bool_cols] = train[bool_cols].astype(int)
test[bool_cols] = test[bool_cols].astype(int)

# 数値変数の欠損値を変換
preprocess = ColumnTransformer(
    transformers=[
        (
            "num", # 処理名
            SimpleImputer(
                strategy="median",
                add_indicator=True
            ), # 処理（欠損値を中央値で保管、値が欠損していたことを示す列を作成）
            num_cols # num_cols列に適用
        )
    ],
    remainder="passthrough", # 処理していない列も含める
)

model = Pipeline([
    ("preprocess", preprocess),
    ("clf", HistGradientBoostingClassifier(random_state=42))
])

X_train, X_valid, y_train, y_valid = train_test_split(
    train,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model.fit(X_train, y_train)

valid_pred = model.predict(X_valid)

print(classification_report(y_valid, valid_pred))

print("F1 macro:", f1_score(y_valid, valid_pred, average="macro"))
print("F1 weighted:", f1_score(y_valid, valid_pred, average="weighted"))

# 全学習データで再学習して提出ファイルを作成
model.fit(train, y)
test_pred = model.predict(test)

submission = pd.DataFrame({
    "id": test_ids,
    "health_condition": test_pred,
})
submission.to_csv("submittion.csv", index=False)
print("Saved submittion.csv")
