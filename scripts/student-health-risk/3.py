import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


train = pd.read_csv("./train.csv")
test = pd.read_csv("./test.csv")
test_ids = test["id"]

y = train["health_condition"]

category_columns = [
    "diet_type",
    "stress_level",
    "sleep_quality",
    "physical_activity_level",
    "smoking_alcohol",
]

ordinal_mappings = {
    "stress_level": {"low": 0, "medium": 1, "high": 2},
    "sleep_quality": {"poor": 0, "average": 1, "good": 2},
    "physical_activity_level": {"sedentary": 0, "moderate": 1, "active": 2},
    "smoking_alcohol": {"no": 0, "occasional": 1, "yes": 2},
}

num_cols = [
    "sleep_duration",
    "heart_rate",
    "bmi",
    "calorie_expenditure",
    "step_count",
    "exercise_duration",
    "water_intake",
]

train = train.drop(columns=["id", "health_condition", "gender"])
test = test.drop(columns=["id", "gender"])

for col, mapping in ordinal_mappings.items():
    missing_col = f"{col}_missing"
    train[missing_col] = train[col].isna().astype(int)
    test[missing_col] = test[col].isna().astype(int)

    train[col] = train[col].map(mapping)
    test[col] = test[col].map(mapping)

    median_value = train[col].median()
    train[col] = train[col].fillna(median_value)
    test[col] = test[col].fillna(median_value)

train["diet_type"] = train["diet_type"].fillna("Missing")
test["diet_type"] = test["diet_type"].fillna("Missing")

train = pd.get_dummies(train)
test = pd.get_dummies(test)
test = test.reindex(columns=train.columns, fill_value=0)

bool_cols = train.select_dtypes(include=["bool"]).columns
train[bool_cols] = train[bool_cols].astype(int)
test[bool_cols] = test[bool_cols].astype(int)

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

model = Pipeline([
    (
        "preprocess",
        preprocess,
    ),
    (
        "clf",
        CatBoostClassifier(
            loss_function="MultiClass",
            eval_metric="TotalF1",
            iterations=1000,
            learning_rate=0.03,
            depth=6,
            random_seed=42,
            verbose=100,
        ),
    ),
])

X_train, X_valid, y_train, y_valid = train_test_split(
    train,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

model.fit(X_train, y_train)
valid_pred = model.predict(X_valid)

print(classification_report(y_valid, valid_pred))
print("F1 macro:", f1_score(y_valid, valid_pred, average="macro"))
print("F1 weighted:", f1_score(y_valid, valid_pred, average="weighted"))

model.fit(train, y)
test_pred = model.predict(test).ravel()

submission = pd.DataFrame({
    "id": test_ids,
    "health_condition": test_pred,
})
submission.to_csv("submittion_catboost.csv", index=False)
print("Saved submittion_catboost.csv")
