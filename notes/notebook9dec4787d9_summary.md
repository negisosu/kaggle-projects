# notebook9dec4787d9.ipynb の処理内容

この notebook は、Kaggle の **House Prices - Advanced Regression Techniques** コンペで、住宅価格 `SalePrice` を予測して `submission.csv` を作成するものです。

## 全体の流れ

1. 必要なライブラリを読み込む
2. House Prices の `train.csv` を読み込む
3. カテゴリ変数をダミー変数化する
4. 欠損値処理と特徴量エンジニアリングを行う
5. 目的変数 `SalePrice` を対数変換する
6. 学習データと検証データに分割する
7. 標準化を行う
8. Ridge 回帰モデルを学習する
9. 検証データで RMSE を確認する
10. `test.csv` に対して予測し、提出ファイルを作成する

## ライブラリの読み込み

`pandas`, `numpy`, `seaborn`, `matplotlib` を読み込んでいます。

また、scikit-learn から以下を読み込んでいます。

- `train_test_split`
- `mean_squared_error`
- `StandardScaler`
- `Ridge`

`LinearRegression` も読み込まれていますが、実際のモデル学習では使われていません。

## データ読み込み

Kaggle の入力ディレクトリを確認したあと、House Prices の `train.csv` を読み込んでいます。

```python
train_file_path = "../input/competitions/house-prices-advanced-regression-techniques/train.csv"
train = pd.read_csv(train_file_path)
train.info()
```

このデータは 1460 行、81 カラムで、目的変数は `SalePrice` です。

## カテゴリ変数の変換

`pd.get_dummies()` を使ってカテゴリ変数を one-hot encoding しています。

```python
train = pd.get_dummies(train)
train = train.drop(columns=['Id'])
```

`Id` は学習に使わないため削除しています。

## 前処理関数

`preprocess(df)` という関数を定義して、欠損値処理、特徴量追加、対数変換、不要カラム削除をまとめています。

### 欠損値処理

数値カラムの欠損値は 0 で補完しています。

主な処理は以下です。

- `GarageYrBlt` が欠損していないかを使って `HasGarage` を作成
- `GarageYrBlt` の欠損を 0 で補完
- `LotFrontage` の欠損を 0 で補完
- `MasVnrArea` の欠損を 0 で補完
- `PoolArea` から `HasPool` を作成
- その他の数値カラムの欠損を 0 で補完
- object 型カラムの欠損を `"None"` で補完

ただし、この notebook では `preprocess()` の前に `pd.get_dummies()` を実行しているため、学習データでは object 型カラムはすでにダミー変数化されています。

### 追加している特徴量

以下の特徴量を新しく作成しています。

| 特徴量 | 内容 |
| --- | --- |
| `HasGarage` | ガレージがあるか |
| `HasPool` | プールがあるか |
| `TotalSF` | 地下室、1階、2階の合計面積 |
| `TotalBath` | 地下を含む浴室数の合計 |
| `HouseAge` | 売却年から建築年を引いた築年数 |
| `RemodAge` | 売却年からリフォーム年を引いた年数 |
| `HasBsmt` | 地下室があるか |
| `HasFireplace` | 暖炉があるか |
| `TotalPorchSF` | ポーチやウッドデッキの合計面積 |

### 対数変換

面積系の特徴量など、値の偏りが大きいカラムに `np.log1p()` を適用しています。

対象カラムは以下です。

- `LotArea`
- `MasVnrArea`
- `BsmtFinSF1`
- `TotalBsmtSF`
- `GrLivArea`
- `GarageArea`
- `WoodDeckSF`
- `OpenPorchSF`
- `TotalSF`

### 削除しているカラム

以下のカラムを学習対象から削除しています。

- `3SsnPorch`
- `MoSold`
- `PoolArea`
- `HasPool`
- `MSSubClass`
- `OverallCond`
- `YrSold`
- `LowQualFinSF`
- `MiscVal`
- `BsmtHalfBath`
- `BsmtFinSF2`

## 学習データの作成

前処理後、外れ値を削除しようとしています。

```python
X = X.drop(
X[
    (X["GrLivArea"] > 4000) &
    (X["SalePrice"] < 300000)
].index
)
```

その後、目的変数 `SalePrice` を `np.log1p()` で対数変換しています。

```python
y = np.log1p(train["SalePrice"])
X = X.drop(columns=["SalePrice"])
```

目的変数を対数変換することで、価格の分布の偏りを抑え、Kaggle の評価指標である RMSLE に近い形で学習できます。

## 学習・検証分割と標準化

データを学習用 80%、検証用 20% に分割しています。

```python
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
```

その後、`StandardScaler` で特徴量を標準化しています。

```python
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

## モデル学習

モデルには Ridge 回帰を使っています。

```python
model = Ridge(alpha=10)
model.fit(X_train_scaled, y_train)
```

Ridge 回帰は線形回帰に L2 正則化を加えたモデルです。特徴量数が多い場合でも、係数が大きくなりすぎることを抑えられます。

## 評価

検証データに対して予測し、RMSE を計算しています。

```python
pred = model.predict(X_test_scaled)
mse = mean_squared_error(y_test, pred)
rmse = mse ** 0.5
print(rmse)
```

notebook 上の出力では、検証 RMSE は以下です。

```text
0.12470932035757247
```

ここでの RMSE は、対数変換後の `SalePrice` に対する RMSE です。

## test データの予測

`test.csv` を読み込み、`Id` を保存します。

その後、学習データと同じように以下を行います。

1. `pd.get_dummies()` でダミー変数化
2. `preprocess()` を適用
3. 学習時の `X` と同じ列に揃える
4. 欠損値を 0 で補完
5. `StandardScaler` で標準化
6. Ridge モデルで予測

予測値は対数価格なので、`np.expm1()` で元の価格に戻しています。

```python
pred_log = model.predict(test_scaled)
pred = np.expm1(pred_log)
```

最後に `Id` と `SalePrice` を持つ提出ファイルを作成します。

```python
submission.to_csv("submission.csv", index=False)
```

## 注意点

- `seaborn`, `matplotlib`, `LinearRegression` は読み込まれていますが、実際の処理では使われていません。
- `preprocess()` の前に `pd.get_dummies()` を実行しているため、object 型カラムの欠損を `"None"` にする処理は学習データではほぼ効いていません。
- 外れ値削除は `GrLivArea` を対数変換したあとに `GrLivArea > 4000` で判定しているため、意図どおりに機能していない可能性があります。
- train と test のカテゴリ差分は、`test.reindex(columns=X.columns, fill_value=0)` で学習時の列に合わせています。
