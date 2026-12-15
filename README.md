# Kaggle Projects

negisosu のKaggle学習・実験コードを、実装内容を確認できるようにまとめたアーカイブです。2026年12月15日に本人所有のKaggle Notebookを取得し、ローカルに残っていた関連コードと統合しました。

前処理、特徴量作成、モデルの学習・比較、交差検証、推論、提出ファイル作成の実装を収録しています。教材・ベースラインを使った学習用Notebookも含み、収録コードすべてを独自実装として主張するものではありません。

## 最初に読むコード

| 対象 | 実装 | 確認できる内容 |
| --- | --- | --- |
| Student Health Risk | [5_ensemble.py](scripts/student-health-risk/5_ensemble.py) | 特徴量追加、XGBoost・LightGBM、交差検証、F1に基づくモデル重みとクラス重みの探索、テスト推論 |
| Student Health Risk | [s6e7.ipynb](notebooks/local/s6e7.ipynb) | LightGBMの学習ログ、評価、提出CSV作成 |
| Stellar Class | [5408_predicting-stellar-class.ipynb](notebooks/local/5408_predicting-stellar-class.ipynb) | 色指数、赤方偏移による分割、XGBoost、検証結果、提出CSV作成 |
| Stellar Class | [train_redshift_split_submission.py](scripts/stellar-class/train_redshift_split_submission.py) | 赤方偏移による分割、色指数・宇宙論的距離の特徴量、XGBoostとHistGradientBoostingの確率平均 |
| Disaster Tweets | [disaster.ipynb](notebooks/kaggle/disaster.ipynb) | テキスト前処理から学習・推論・提出まで |

## ディレクトリ

```text
notebooks/kaggle/            Kaggleから取得した本人所有のNotebook
notebooks/local/             ローカルで見つかったNotebookの別版
scripts/student-health-risk/ 健康リスク予測のモデル比較とアンサンブル
scripts/stellar-class/       天体分類スクリプト
notes/                      既存の実験・大会メモ
manifest.json               公開ファイルの取得元・SHA-256
requirements.txt            主要実験で使用するパッケージ一覧
_local_only/                ローカル保存専用（Git管理・公開対象外）
```

取得したコードと実行出力は保存時の状態を保っています。同一内容でも取得元や版が違うものは残しています。過去の全バージョンを網羅した履歴ではありません。

## Kaggleから取得した10件

以下は取得時に `negisosu` が所有していたNotebookです。リンク先は取得時点で非公開のため、第三者には表示されない場合があります。実装はこのリポジトリ内のファイルを参照してください。

| Kaggle識別子 | 対象・用途 | 保存ファイル |
| --- | --- | --- |
| [disaster](https://www.kaggle.com/code/negisosu/disaster) | Disaster Tweets | [Notebook](notebooks/kaggle/disaster.ipynb) |
| [ec30c335dd](https://www.kaggle.com/code/negisosu/ec30c335dd) | Health Riskベースライン | [保存済み版](notebooks/kaggle/ec30c335dd.ipynb)・[下書き](notebooks/kaggle/ec30c335dd.draft.ipynb) |
| [health-lisk](https://www.kaggle.com/code/negisosu/health-lisk) | Health Risk | [Notebook](notebooks/kaggle/health-lisk.ipynb) |
| [notebook9dec4787d9](https://www.kaggle.com/code/negisosu/notebook9dec4787d9) | House Prices | [Notebook](notebooks/kaggle/notebook9dec4787d9.ipynb) |
| [notebook0325175df8](https://www.kaggle.com/code/negisosu/notebook0325175df8) | House Prices・TFDFの試行 | [Notebook](notebooks/kaggle/notebook0325175df8.ipynb) |
| [notebook8bafa32c41](https://www.kaggle.com/code/negisosu/notebook8bafa32c41) | House Prices・TFDFベースライン | [Notebook](notebooks/kaggle/notebook8bafa32c41.ipynb) |
| [start-book-2-5](https://www.kaggle.com/code/negisosu/start-book-2-5) | Titanic・教材のモデル比較 | [保存済み版](notebooks/kaggle/start-book-2-5.ipynb)・[下書き](notebooks/kaggle/start-book-2-5.draft.ipynb) |
| [start-book-2-4](https://www.kaggle.com/code/negisosu/start-book-2-4) | Titanic・教材の特徴量作成 | [下書き](notebooks/kaggle/start-book-2-4.ipynb) |
| [notebook890da790e1](https://www.kaggle.com/code/negisosu/notebook890da790e1) | Titanic・教材の初回提出 | [Notebook](notebooks/kaggle/notebook890da790e1.ipynb) |
| [notebook30bf5cea95](https://www.kaggle.com/code/negisosu/notebook30bf5cea95) | Titanic・教材の探索的分析 | [下書き](notebooks/kaggle/notebook30bf5cea95.ipynb) |

一覧に表示されていた他の方が所有する3件は、取得対象から除外しています。

## 健康リスク予測の試行

| スクリプト | モデル・処理 |
| --- | --- |
| [1.py](scripts/student-health-risk/1.py) | HistGradientBoostingによるベースライン |
| [2.py](scripts/student-health-risk/2.py) | LightGBM |
| [3.py](scripts/student-health-risk/3.py) | CatBoost |
| [4.py](scripts/student-health-risk/4.py) | XGBoost、3分割交差検証、クラス重みの調整 |
| [5_ensemble.py](scripts/student-health-risk/5_ensemble.py) | XGBoost・LightGBMのアンサンブルと重み探索 |

順序カテゴリの数値化、中央値による補完、欠損フラグ、one-hot encoding、睡眠に関する特徴量などの処理は各ファイルで確認できます。モデルごとに前処理や検証方法が異なるため、単純な同条件比較ではありません。

## 実行方法

### Notebook

Kaggle Notebookに `.ipynb` をインポートし、コード内のパスに対応する大会データを追加して実行してください。大会データの取得には、Kaggleへのログインや各大会の参加規約への同意が必要になる場合があります。

- [Predicting Student Health Risk](https://www.kaggle.com/competitions/playground-series-s6e7/data)
- [Predicting Stellar Class](https://www.kaggle.com/competitions/playground-series-s6e6/data)
- [Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started/data)
- [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
- [Titanic](https://www.kaggle.com/competitions/titanic/data)

一部の下書きや探索用Notebookは、途中の状態や別セルで作成した変数を前提としており、そのまま先頭から完走するとは限りません。ローカル実行時は `/kaggle/input/...`、`/kaggle/working/...` などの入出力パスを環境に合わせて変更してください。

### Pythonスクリプト

主要な実験用パッケージは `requirements.txt` にまとめています。過去の正確な依存バージョンは記録がないため、完全再現用の固定環境ではありません。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

健康リスク予測では、取得した `train.csv` と `test.csv` を `scripts/student-health-risk/` に配置し、そのディレクトリを作業場所にして実行します。

```sh
cd scripts/student-health-risk
python 5_ensemble.py
```

天体分類では、`scripts/stellar-class/` に対応する `train.csv` と `test.csv` を配置して実行します。

```sh
python scripts/stellar-class/train_redshift_split_submission.py
```

TensorFlow Decision Forestsを使うHouse PricesのNotebookは、通常の実験環境と分けて、Notebookの記録に対応するTensorFlow・TFDFの組み合わせを用意してください。TFDFは `requirements.txt` には含めていません。

## スコアの読み方

- 天体分類の `5408_predicting-stellar-class.ipynb` には、検証Accuracy `0.9658093011171733` と提出CSV保存の実行出力が残っています。
- Notebookに記録された検証値と、KaggleのPublic / Private Leaderboardの値は別の評価です。
- 最終提出のスコアと各ローカルファイルの対応は未確認です。このリポジトリは特定スコアを再現したという主張をしていません。
- `notes/` は既存メモをそのまま収録しています。「Notebook紛失」や過去のスコアなど、今回の回収結果・現在の状態と一致しない記述もあります。

## 出典・保存範囲

Titanicの `start-book-*`、`notebook890da790e1`、`notebook30bf5cea95` は、日本語コメント付き教材サンプルを使った学習記録です。関連教材コードは [upura/python-kaggle-start-book](https://github.com/upura/python-kaggle-start-book) を参照してください。House PricesのTFDF Notebookもベースライン・チュートリアルに沿った学習記録を含み、元の説明・リンクを保持しています。

学習・テストデータ、提出CSV、キャッシュはGitHubに登録していません。手元の対応データ・予測CSVは `_local_only/` に保存しています。また、他の方の名前・学籍番号を含み、作成者を確認できなかったローカルNotebook2本も、同フォルダーでの保存に留めています。

今回の整理では学習の再実行やKaggleへの再提出は行っていません。Notebookの構造、Pythonスクリプトの構文、ファイル整合性を検査しています。
