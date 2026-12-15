# 4.py の処理内容

このスクリプトは、`train.csv` を使って健康状態 `health_condition` を予測する多クラス分類モデルを学習し、`test.csv` に対する提出ファイル `submittion_xgboost.csv` を作成します。

## 全体の流れ

1. `train.csv` と `test.csv` を読み込む
2. 目的変数 `health_condition` を数値ラベルに変換する
3. 欠損値処理とカテゴリ変数の数値化を行う
4. XGBoost の分類モデルを作成する
5. Stratified KFold で 3 分割の交差検証を行う
6. OOF 予測で validation スコアを確認する
7. OOF 予測確率を使ってクラス別の確率重みを調整する
8. test の予測確率に最適な重みをかけて提出ファイルを作成する

## データ読み込み

`train.csv` と `test.csv` を pandas で読み込みます。

`test.csv` の `id` は提出ファイルで必要になるため、`test_ids` として保存します。

```python
train = pd.read_csv("./train.csv")
test = pd.read_csv("./test.csv")
test_ids = test["id"]
```

## 目的変数の変換

目的変数は `health_condition` です。

XGBoost は文字列ラベルをそのまま扱わないため、`LabelEncoder` で以下のような数値ラベルに変換します。

- `at-risk`
- `fit`
- `unhealthy`

予測後は `inverse_transform` で元の文字列ラベルに戻します。

## 使用する特徴量

`id` と `health_condition` は学習に使わないため削除します。


```python
train = train.drop(columns=["id", "health_condition"])
test = test.drop(columns=["id"])
```

## 順序カテゴリの処理

以下のカテゴリ変数は、大小関係があるものとして整数に変換しています。

| カラム | 変換 |
| --- | --- |
| `stress_level` | `low=0`, `medium=1`, `high=2` |
| `sleep_quality` | `poor=0`, `average=1`, `good=2` |
| `physical_activity_level` | `sedentary=0`, `moderate=1`, `active=2` |
| `smoking_alcohol` | `no=0`, `occasional=1`, `yes=2` |

また、それぞれのカラムについて欠損していたかどうかを表すフラグ列も追加します。

例:

```python
stress_level_missing
sleep_quality_missing
```

欠損値は、変換後の中央値で補完しています。

## 名義カテゴリの処理

`diet_type` と `gender` は順序がないカテゴリとして扱います。

欠損値は `"Missing"` というカテゴリに置き換えます。

```python
train["diet_type"] = train["diet_type"].fillna("Missing")
test["diet_type"] = test["diet_type"].fillna("Missing")
train["gender"] = train["gender"].fillna("Missing")
test["gender"] = test["gender"].fillna("Missing")
```

その後、`pd.get_dummies()` で one-hot encoding します。

`test` 側に存在しない列や、逆に `train` 側にしかない列があっても列数がずれないように、`test` の列を `train` に合わせています。

```python
test = test.reindex(columns=train.columns, fill_value=0)
```

## 数値特徴量の欠損処理

以下の数値カラムは `SimpleImputer` で中央値補完します。

- `sleep_duration`
- `heart_rate`
- `bmi`
- `calorie_expenditure`
- `step_count`
- `exercise_duration`
- `water_intake`

`add_indicator=True` を指定しているため、数値カラムについても欠損していたかどうかを表す indicator 列が追加されます。

## モデル

モデルには `XGBClassifier` を使います。

主な設定は以下です。

| パラメータ | 値 |
| --- | --- |
| `objective` | `multi:softprob` |
| `eval_metric` | `mlogloss` |
| `n_estimators` | `1000` |
| `learning_rate` | `0.03` |
| `max_depth` | `6` |
| `subsample` | `0.9` |
| `colsample_bytree` | `0.9` |
| `tree_method` | `hist` |

`Pipeline` で前処理 `preprocess` と XGBoost `clf` をまとめています。

## Stratified KFold

`StratifiedKFold` を使って 3 分割の交差検証を行います。

```python
skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
```

通常の KFold ではなく Stratified KFold を使うことで、各 fold の `health_condition` のクラス比率が元データに近くなるように分割しています。

各 fold では以下を行います。

1. 学習用データと検証用データに分ける
2. 学習データでモデルを学習する
3. 検証データの予測確率を取得する
4. OOF 予測として保存する
5. test データの予測確率を fold ごとに平均する

## クラス不均衡への対応

`health_condition` はクラスの偏りがあるため、`compute_sample_weight(class_weight="balanced")` でサンプル重みを作っています。

ただし、そのまま使うと少数クラスを強く補正しすぎる可能性があるため、`WEIGHT_ALPHA = 0.25` を使って重みを弱めています。

```python
sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
sample_weight = sample_weight ** WEIGHT_ALPHA
```

この重みは XGBoost の `fit` に `clf__sample_weight` として渡しています。

## OOF 予測

OOF は Out-of-Fold の略です。

各 fold で、その fold の検証データに対する予測を保存します。全 fold が終わると、全学習データに対して「自分自身を学習に使っていないモデルからの予測」が得られます。

この OOF 予測を使って、以下のスコアを計算します。

- `classification_report`
- `OOF F1 macro`
- `OOF F1 weighted`

## 予測確率の重み調整

XGBoost の `predict_proba()` は各クラスの予測確率を返します。

通常は最も確率が高いクラスを予測値にしますが、macro F1 を上げたい場合、少数クラスの確率を少し補正した方が良いことがあります。

このスクリプトでは、`fit` と `unhealthy` の確率にかける重みを探索しています。

```python
for fit_weight in np.linspace(0.4, 1.4, 21):
    for unhealthy_weight in np.linspace(0.4, 1.4, 21):
```

探索範囲は `0.4` から `1.4` までです。

OOF 予測に対して最も `F1 macro` が高くなる重みを `best_weights` として保存します。

## 提出ファイルの作成

test データについては、各 fold のモデルが出した予測確率を平均しています。

最後に、その平均予測確率に `best_weights` をかけて、最も値が大きいクラスを最終予測にします。

```python
test_pred = np.argmax(test_proba * best_weights, axis=1)
```

数値ラベルを元の文字列ラベルに戻し、提出用の CSV を作成します。

```python
submission.to_csv("submittion_xgboost.csv", index=False)
```

## 現在の特徴

- `gender` を特徴量として使用している
- 欠損フラグを積極的に追加している
- 3-fold の Stratified KFold で検証している
- class weight を弱めに入れてクラス不均衡に対応している
- OOF 予測を使って `fit` / `unhealthy` の確率重みを調整している
- fold ごとの test 予測確率を平均して提出を作っている

## 注意点

- `n_estimators=1000` で early stopping がないため、実行時間は長めです。
- `category_columns` は定義されていますが、現在のコード内では直接使われていません。
- 提出ファイル名は `submittion_xgboost.csv` です。`submission` ではなく `submittion` という綴りになっています。
