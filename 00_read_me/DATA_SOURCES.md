# 地球検証で利用予定の外部データ

最新版・正式配布元を確認して取得すること。

- NOAA ETOPO 2022
  - 全球の地表・海底起伏
  - 実標高と海底地形に使用

- Beck et al. Köppen–Geiger climate classification
  - 観測ベースの現在気候区分
  - 全球混同行列の正解ラスターに使用

- WorldClim 2.1 または同等の観測平年値
  - 月別気温・降水の定量比較に使用

取得物は `data/raw/`、加工物は `data/processed/` に置き、
取得URL、版、期間、解像度、ライセンス、SHA256を `data/manifest.json` に残す。
