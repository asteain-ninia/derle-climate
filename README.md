# 出界気候モデル（ローカルCodex作業版）

引継ぎ元の説明は `README_FIRST.md`、プロジェクト規約は `AGENTS.md` を参照してください。
この作業版では、アーカイブ済みの v0.5/v0.6 を `02_current_models/` に保存したまま、
設定・派生入力・生成物を分離して再実行できるようにしています。

## セットアップ

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python scripts\bootstrap_processed_inputs.py
.venv\Scripts\python -m pytest
```

## 実行

```powershell
.venv\Scripts\python 02_current_models\v06_earth\simulate_earth_v06.py
.venv\Scripts\python 02_current_models\v07_earth\simulate_earth_v07.py
.venv\Scripts\python 02_current_models\v08_earth\simulate_earth_v08.py
.venv\Scripts\python 02_current_models\v09_earth\simulate_earth_v09.py
.venv\Scripts\python scripts\calibrate_temperature_v10.py
.venv\Scripts\python 02_current_models\v10_earth\simulate_earth_v10.py
.venv\Scripts\python scripts\evaluate_earth_models.py
.venv\Scripts\python 02_current_models\v05_shukkai\simulate_climate_v05.py
.venv\Scripts\python 02_current_models\v10_shukkai\simulate_shukkai_v10.py
.venv\Scripts\python scripts\evaluate_shukkai_v10_ablation.py
```

- 地球 v0.6 の生成物: `outputs/v06_earth/`
- 地球 v0.7（降水単位・分類不変条件修正）の生成物: `outputs/v07_earth/`
- 地球 v0.8（ETOPO 2022実標高）の生成物: `outputs/v08_earth/`
- 地球 v0.9（温度関数namespace修正）の生成物: `outputs/v09_earth/`
- 地球 v0.10（全球気温校正・受入ゲート棄却）の実験生成物: `outputs/v10_earth/`
- 出界 v0.5 復元実行の生成物: `outputs/v05_shukkai_reconstructed/`
- 出界 v0.10（棄却版の温度項を切り分けた実験）の生成物: `outputs/v10_shukkai/`
- 観測ラスター評価と出界アブレーション: `reports/`
- 実行設定: `config/`
- 入力由来情報: `data/manifest.json`

## 既知の再現性制約

引継ぎパックに、旧コードが参照していた `climate_model_v03.npz` は含まれていません。
土地・標高は v0.5 の保存結果から無損失で取り出せますが、元の `sst_anom` は復元不能です。
そのため出界側は同じ海陸・標高から海流関数でSST偏差を再構築し、アーカイブ済み v0.5 と区別して出力します。
