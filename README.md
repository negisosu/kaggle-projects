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

## Kaggleから取得した10件

※リンク先は`negisosu`の認証情報がないと取得不可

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

## ローカルから取得した16件

| ファイル名 | 対象・用途 | 保存ファイル |
| --- | --- | --- |
| 5408_predicting-stellar-class.ipynb | Stellar Class・赤方偏移で分割したXGBoost | [Notebook](notebooks/local/5408_predicting-stellar-class.ipynb) |
| Health Lisk.ipynb | Health Risk・HistGradientBoostingの試行 | [Notebook](notebooks/local/Health%20Lisk.ipynb) |
| s6e7.ipynb | Health Risk・LightGBMの学習・評価・提出CSV作成 | [Notebook](notebooks/local/s6e7.ipynb) |
| カテゴリ変数 判定方法.ipynb | Health Risk・前処理を関数化したベースライン | [Notebook](notebooks/local/カテゴリ変数%20判定方法.ipynb) |
| Disaster Analysis.ipynb | Disaster Tweets・テキスト前処理・学習・推論 | [Notebook](notebooks/local/Disaster%20Analysis.ipynb) |
| notebook9dec4787d9.ipynb | House Prices・特徴量作成・学習・推論 | [Notebook](notebooks/local/notebook9dec4787d9.ipynb) |
| train_redshift_split_submission.py | Stellar Class・赤方偏移による分割とモデルの確率平均 | [Python](scripts/stellar-class/train_redshift_split_submission.py) |
| 1.py | Health Risk・HistGradientBoosting | [Python](scripts/student-health-risk/1.py) |
| 2.py | Health Risk・LightGBM | [Python](scripts/student-health-risk/2.py) |
| 3.py | Health Risk・CatBoost | [Python](scripts/student-health-risk/3.py) |
| 4.py | Health Risk・XGBoost、交差検証、クラス重みの調整 | [Python](scripts/student-health-risk/4.py) |
| 5_ensemble.py | Health Risk・XGBoostとLightGBMのアンサンブル、重み探索 | [Python](scripts/student-health-risk/5_ensemble.py) |
| 4_py_description.md | Health Risk・4.pyの実装説明 | [メモ](notes/4_py_description.md) |
| competitions.md | 取り組んだ大会・手法・結果の記録 | [メモ](notes/competitions.md) |
| memo.md | Health Risk・変数とカテゴリ値の整理 | [メモ](notes/memo.md) |
| notebook9dec4787d9_summary.md | House Prices・Notebookの実装説明 | [メモ](notes/notebook9dec4787d9_summary.md) |

## 実行方法

### Notebook

Kaggle Notebookに `.ipynb` をインポートし、コード内のパスに対応する大会データを追加して実行してください。大会データの取得には、Kaggleへのログインや各大会の参加規約への同意が必要になる場合があります。

- [Predicting Student Health Risk](https://www.kaggle.com/competitions/playground-series-s6e7/data)
- [Predicting Stellar Class](https://www.kaggle.com/competitions/playground-series-s6e6/data)
- [Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started/data)
- [House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data)
- [Titanic](https://www.kaggle.com/competitions/titanic/data)

ローカル実行時は `/kaggle/input/...`、`/kaggle/working/...` などの入出力パスを環境に合わせて変更してください。

### Pythonスクリプト

主要な実験用パッケージは `requirements.txt` にまとめています。過去の正確な依存バージョンは記録がないため、完全再現用の固定環境ではありません。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```
