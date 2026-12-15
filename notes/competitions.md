# 取り組んだ Kaggle コンペ

## 取り組んだコンペ

- **Titanic - Machine Learning from Disaster**
- **House Prices - Advanced Regression Techniques**
- **Natural Language Processing with Disaster Tweets**
- **Predicting Stellar Class**
- **Predicting Student Health Risk**

## **Titanic - Machine Learning from Disaster**

### 概要

乗客の属性情報をもとに、タイタニック号の沈没事故で生存したかどうかを予測する二値分類コンペです。年齢、性別、客室クラス、運賃、同乗家族数などの特徴量から、生存確率に影響する要因を捉えることが目的です。

目的変数は `Survived` です。使用できる主なカラムは `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked` です。`PassengerId` は提出用の識別子として使います。

### 結果

Kaggleの教科書のテンプレート実行なので、特に言及することなし。

## **House Prices - Advanced Regression Techniques**

### 概要

住宅のさまざまな属性情報を使って、最終的な販売価格を予測する回帰コンペです。土地や建物の広さ、築年数、立地、設備、品質評価など多くの特徴量が含まれており、欠損値処理やカテゴリ変数の扱い、特徴量エンジニアリングが重要になります。

目的変数は `SalePrice` です。使用できるカラムは `MSSubClass`, `MSZoning`, `LotFrontage`, `LotArea`, `Street`, `Alley`, `LotShape`, `LandContour`, `Utilities`, `LotConfig`, `LandSlope`, `Neighborhood`, `Condition1`, `Condition2`, `BldgType`, `HouseStyle`, `OverallQual`, `OverallCond`, `YearBuilt`, `YearRemodAdd`, `RoofStyle`, `RoofMatl`, `Exterior1st`, `Exterior2nd`, `MasVnrType`, `MasVnrArea`, `ExterQual`, `ExterCond`, `Foundation`, `BsmtQual`, `BsmtCond`, `BsmtExposure`, `BsmtFinType1`, `BsmtFinSF1`, `BsmtFinType2`, `BsmtFinSF2`, `BsmtUnfSF`, `TotalBsmtSF`, `Heating`, `HeatingQC`, `CentralAir`, `Electrical`, `1stFlrSF`, `2ndFlrSF`, `LowQualFinSF`, `GrLivArea`, `BsmtFullBath`, `BsmtHalfBath`, `FullBath`, `HalfBath`, `BedroomAbvGr`, `KitchenAbvGr`, `KitchenQual`, `TotRmsAbvGrd`, `Functional`, `Fireplaces`, `FireplaceQu`, `GarageType`, `GarageYrBlt`, `GarageFinish`, `GarageCars`, `GarageArea`, `GarageQual`, `GarageCond`, `PavedDrive`, `WoodDeckSF`, `OpenPorchSF`, `EnclosedPorch`, `3SsnPorch`, `ScreenPorch`, `PoolArea`, `PoolQC`, `Fence`, `MiscFeature`, `MiscVal`, `MoSold`, `YrSold`, `SaleType`, `SaleCondition` です。`Id` は提出用の識別子として使います。

### 結果

#### 特徴量エンジニアリング

| 特徴量 | 内容 |
| --- | --- |
| `HasGarage` p| ガレージがあるか |
| `HasPool` | プールがあるか |
| `TotalSF` | 地下室、1階、2階の合計面積 |
| `TotalBath` | 地下を含む浴室数の合計 |
| `HouseAge` | 売却年から建築年を引いた築年数 |
| `RemodAge` | 売却年からリフォーム年を引いた年数 |
| `HasBsmt` | 地下室があるか |
| `HasFireplace` | 暖炉があるか |
| `TotalPorchSF` | ポーチやウッドデッキの合計面積 |

これらを追加し、カテゴリ変数に関してはpd.get_dummies()によって、ダミー変数にした

#### スコア

**0.14402**

## **Natural Language Processing with Disaster Tweets**

### 概要

ツイート本文をもとに、その投稿が実際の災害に関するものかどうかを判定する自然言語処理の二値分類コンペです。短いテキストに含まれる単語や文脈を利用して、比喩的な表現と実際の災害報告を区別することが目的です。

目的変数は `target` です。使用できるカラムは `keyword`, `location`, `text` です。`id` は提出用の識別子として使います。

### 結果

Notebook紛失

#### スコア

**0.79681**

## **Predicting Stellar Class**

### 概要

天体観測データをもとに、観測対象がどの恒星・天体クラスに属するかを予測する分類コンペです。光度、色、温度、スペクトルなどの観測特徴量を利用し、天体の性質を機械学習モデルで分類します。

目的変数は `class` です。分類対象は `GALAXY`, `QSO`, `STAR` です。使用できるカラムは `alpha`, `delta`, `u`, `g`, `r`, `i`, `z`, `redshift` などの観測特徴量です。データセットによっては `obj_ID`, `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `spec_obj_ID`, `plate`, `MJD`, `fiber_ID` などの識別子や観測管理用のカラムも含まれます。

### 結果

Notebook紛失

#### スコア

**0.95552**

## **Predicting Student Health Risk**

### 概要

学生の生活習慣や身体情報をもとに、健康状態のリスクを予測する多クラス分類コンペです。睡眠時間、心拍数、BMI、歩数、運動時間、水分摂取量、食事、ストレス、睡眠の質、身体活動レベル、喫煙・飲酒などの特徴量から、健康状態を分類します。

目的変数は `health_condition` です。使用できるカラムは `sleep_duration`, `heart_rate`, `bmi`, `calorie_expenditure`, `step_count`, `exercise_duration`, `water_intake`, `diet_type`, `stress_level`, `sleep_quality`, `physical_activity_level`, `smoking_alcohol`, `gender` です。`id` は提出用の識別子として使います。

### 結果

#### 特徴量エンジニアリング

1. 順序カテゴリ変数を数値に変換
2. 数値変数の欠損値を中央値で補完
3. カテゴリ変数の欠損値をMissingに統一
4. カテゴリ変数をダミー変数化
5. 睡眠に関する値で、`sleep_score`を追加

#### モデル

- XGBoost
- LightGBM

これら二つのアンサンブル。重みの決定は比率を変更した時のF1スコアで自動調整しました。

#### スコア

**0.89522**

## コンペ間の共通点・相違点

### 共通点

どのコンペも、与えられた `train.csv` から目的変数と特徴量の関係を学習し、`test.csv` に対して予測して提出ファイルを作成する流れは共通しています。また、欠損値処理、カテゴリ変数の変換、不要な識別子カラムの除外など、特徴量エンジニアリングなどを丁寧に行う必要があります。

### 相違点

予測する対象とデータの種類が違います。Titanic、Disaster Tweets、Stellar Class、Student Health Risk は分類問題で、House Prices は住宅価格を予測する回帰問題です。

扱うデータも異なります。Titanic と Student Health Risk は表形式データ、House Prices は特徴量数の多い表形式データ、Disaster Tweets はテキストデータ、Stellar Class は天体観測の数値データが中心です。

## 全体を通した精度向上の工夫

後半のコンペではkaggleの流れが少し掴めてきていたため、特徴量エンジニアリングの重要性が実感できており、特徴量エンジニアリングを行う時間を伸ばしました。また、このようなtrain→model→test→csvのような明確な教師あり学習では、Pipelineが使用しやすいため、基本的なモデル構築やアンサンブルの流れを短縮化することができ、具体的な数値と向き合う時間を増やすことができました。

## 全体を通して学んだこと

基本的な教師あり学習の流れを学ぶことができました。表形式のデータから、数値をそれぞれのモデルで使用できる状態に整形し、必要であれば変数を組み合わせるなどして、意味的に強くなる変数を作成して、モデルのアンサンブルや、交差検証を通してスコアを向上させるといった機械学習の基礎を学ぶことができました。
12~14回の自由選択のコンペでは、既存のtrain→model→test→csvのような流れではなく、モデル自体を構築するものや、公開APIを使用するものなど特殊なものに取り組めば良かったと少し後悔はあります。