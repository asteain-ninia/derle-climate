# 引き継ぎ監査報告 — Codex → Claude Code (2026-07-17)

このプロジェクトは 2026-07-16〜17 の Codex セッション（gpt-5.6-sol, 152M tokens）から
Claude Code へ引き継がれた。本文書はその際の全面調査の結果で、**リポジトリ内のどの
文書にも記録されていない発見**を含む。生データは `takeover_audit_raw_2026-07-17.json`
（6並列リーダー＋ギャップ検査エージェントの全出力）。

- 移行元（原本・保存）: `C:\Users\asteain-ninia\Documents\Codex\2026-07-16\files-mentioned-by-the-user-codex\work\imported_handoff\Shukkai_Climate_Codex_Handoff`
- Codex セッションの成果報告・図・再現zip: `docs/codex_session_2026-07-16/outputs/`
- Codex セッションの実験スクリプト群: `docs/codex_session_2026-07-16/work_scripts/`
- Codex 生ログ（rollout, 34.6MB）: `C:\Users\asteain-ninia\.codex\sessions\2026\07\16\rollout-2026-07-16T15-01-23-019f6983-f4ef-74d2-a3fc-a10dc2388fe2.jsonl`

## 現況（2026-07-17 時点の正）

最新状態の一次ソースは `reports/HANDOFF_STATUS_2026-07-16.md` と
`reports/CLAUDE_FABLE_REVIEW_V11.md` と `config/v11_earth.json` の decision.status。
**`00_read_me/` は引き継ぎパック作成時（v0.5/v0.6 時代）のスナップショットで古い。
`README.md` の「17ゲート」記述も古い。**

- Earth v11: 全球校正 89.46%（15分類）/ 94.08%（大分類）、受入ゲート 20/20 PASS
- ただし配備パイプラインの厳格空間OOF（60°×6fold、境界±15°緩衝）は 56.54% / 73.66%
- 物理基礎場のみ: 64.88% / 79.47% — **フルML(56.54%)が学習ゼロの基礎場に負ける**
- → v11 は「高信頼で採用」から「再検証を要する暫定転用」へ格下げ済み
- 従来併記の「OOF 70.08%」は別物（診断用直接分類器）。配備回帰の汎化値ではない
- 月別降水NaN評価バグは修正済み（月降水RMSE 9.22mm、位相中央値0.076月、P90 0.261月）
- テスト 46件 PASS（引き継ぎ時44件。2026-07-17 のガードテスト2件追加後も全PASS）

次段階5項目の定義元は `reports/CLAUDE_FABLE_REVIEW_V11.md` 末尾（NEXT_TASK.md の
フェーズA〜Eは旧世代）:
1. 出界用SST再構成器を Earth へ適用する閉ループ試験（最優先）
2. 物理基礎場中心・空間CV学習の補正器への再設計（深いXGBoost全面置換は避ける）
3. Earth特徴空間からの距離による適用域・信頼度レイヤ（1°/0.5°）
4. 0.5°ダウンスケールの Earth 地形再現試験
5. ΔT緯度増幅×全球P応答の感度行列 → 安全な主題図第1陣

## アーキテクチャ要点

- 2段構え: 決定論物理ソルバ（基礎場）＋ XGBoost補正層（月別T/P回帰、128特徴、
  絶対値ターゲット）。分類は規則ベース `classify_koppen`（学習なし）
- 物理プリミティブの実体は `02_current_models/v05_shukkai/simulate_climate_v05.py`
  （currents/wind_field/simulate 等）。v10 が v05 の一部を **exec で取り込み**、
  v11 の train/simulate がさらに v10 を exec する **3段exec連鎖**。区切りコメント
  （`'# ---(75個)\nearth_cfg='` 等の文字列split）を編集すると4系統が連鎖崩壊する
- SST再構成の非対称（Fable査読の最優先懸念）: Earth は `currents()`（±6.8°C clip
  あり）、出界は `bathy_scenario()`（cold重畳、**再クリップなし**）
- 128特徴 = 基礎38 ＋ 月次水文8 ＋ 地形形態16 ＋ 方向別64 ＋ 月位相2。
  絶対経度・地域名・観測クラス・観測点IDは排除（テストで強制）
- 正解データ: Beck et al. Köppen–Geiger 1991–2020 Figshare v2
  （doi 10.6084/m9.figshare.21789074.v2）の区分ラスター＋underpinning月別T/P、
  NOAA ETOPO 2022。`data/manifest.json` に SHA256 記録済み

パイプライン実行順:
`bootstrap_processed_inputs.py` → `fetch_earth_validation_data.py` →
基礎場生成（※下記地雷3）→ `02_current_models/v11_earth/train_earth_v11.py` →
`evaluate_earth_models.py`（20ゲート）→ OOF診断3種（continuous_oof / oof_blend /
oof_classifier_sweep）→ 出界転用 `simulate_shukkai_v11.py`（凍結.ubj、全球調整は
8.000°C一様オフセット＋690mm単一倍率の2つのみ）→ 0.5°ダウンスケール → 感度掃引

## 地雷（リポジトリ未記録の発見 — 対処するまで残る）

1. **公式OOF記録の `feature_names_match_deployed: false` は記録バグ。**
   `scripts/evaluate_v11_continuous_oof.py` 346-348行がタプルとリストを `==` 比較
   （Pythonでは常にFalse）。特徴名の実体は配備側と完全一致することを検証済み
   （`simulate_shukkai_v11.py` 174行は tuple() 変換して比較するため転用側assertは
   正しい）。56.54% の「配備と同一パイプライン」根拠を守るため要修正
2. **公式OOF値(56.54%)を固定するテストが存在しない。** テストが守るのは旧・直接
   分類器の 70.08% のみ。`evaluate_v11_continuous_oof.py --adopt-report` を既定
   引数のまま再実行すると公式記録が黙って上書きされる。**公式記録の再現には
   `--buffer-deg 15` 必須（スクリプト既定は 24.0）**
3. **`02_current_models/v11_earth/models/base_earth_physics.npz`（物理基礎場、
   2026-07-16 16:58生成）の生成スクリプトがパック内に存在しない。** 参照コードは
   あるが生成コードなし。基礎場路線に進む前に再現手段の確保が必要
4. **git は成果物を運べない。** `.gitignore` が `outputs/*`・`data/raw/*` を除外、
   `.gitattributes` が *.npz/*.png/*.zip を LFS 指定。物理コピーのみが完全な
   引き継ぎ経路（本ディレクトリはその物理コピー）。移行時点で HEAD は ca20be1
   （v10棄却）、v11一式 32エントリが未コミットだった
5. **「1°対応後も出界v0.11数値と完全一致」の主張は検証不能。**
   `outputs/v11_shukkai/summary.json`（7/16 21:58生成）の後に生成元
   `simulate_shukkai_v11.py` が改変されている（7/17 00:59）。現行コードでの
   再実行照合が必要
6. `reports/v11_artifact_manifest.tsv` の SHA256 は **6件全部不一致**（7/16 19:31
   生成後、季節位相修正採用 7/17 00:34 で全成果物が再生成されたため）。要再生成
7. `scripts/evaluate_shukkai_v10_ablation.py` は main() ガードなし —
   **import しただけで45反復×3変種の重い計算が走る**
8. `evaluate_v11_season_phase_fix.py --adopt` は公式npzを**バックアップなしで上書き**
9. ブレンド65.15%の帰属に曖昧さ: best_detailed（shallow 0.2 + base 0.9、65.1505%）
   と best_robust（shallow 1.0 + base 0.9、65.1409%）は別candidate。次段階2で
   再現すべき重みを確認してから使うこと

## 実行環境（2026-07-17 検証済み）

- グローバル Python 3.12.0（`C:\Users\asteain-ninia\AppData\Local\Programs\Python\Python312`）
  + numpy 2.1.2 + xgboost 3.3.0 + scipy/matplotlib/netCDF4/Pillow。venv・ロック
  ファイルは無い（環境凍結の記録も無い）
- GPU: RTX 4080 16GB。XGBoost系6スクリプトは cuda 既定（GPU無し環境では
  `--device cpu` 明示が必要）。厳格OOF一周の実測 100.81秒（cuda）
- テスト: `python -m pytest tests -q` → 46件 PASS（引き継ぎ時44件＋ガードテスト2件）
- I/O は encoding='utf-8' 明示で日本語Windows安全。自作スクリプトで読む際も
  utf-8 明示のこと（`python -X utf8` が無難）
- data/raw・data/processed・tmp/pdfs 完備 — ネットワーク再取得なしで全パイプ
  ライン再実行可能
- モデル形式: XGBoost は .ubj（`XGBRegressor().load_model()`）。xgboost 3.3系で
  保存されたため下位版でのload互換は未検証

## 追記 2026-07-17（地雷対処セッション）

地雷 1・2・3・5・6・7・8・9 を対処した（4 は性質上残る）。

- **地雷1 対処済み**: `evaluate_v11_continuous_oof.py` の比較を `feature_names_match()`
  （タプル/リスト非依存）に修正。`--buffer-deg 15` で再実行し、公式記録
  56.5443…% / 73.6608…% を**ビット一致で再現**、修正後フラグは true。この根拠に
  基づき公式記録 `reports/earth_validation_v11.json` の
  `feature_names_match_deployed` を false→true に修正（数値は一切触っていない。
  修正前のバックアップは `reports/earth_validation_v11.pre-claude-20260717.bak.json`）
- **地雷2 対処済み**: `tests/test_v11_continuous_oof.py` に公式OOF記録
  （56.54%/73.66%・buffer 15・fold 6・feature 128 等）を固定するガードテストを追加
- **地雷3 対処済み — ただし重大な発見を伴う（下記）**:
  生成手段は `scripts/generate_base_earth_physics.py` として確保。実行検証済みで、
  凍結npzの**全9キーをビット一致で再現**する
- **地雷5 対処済み**: `simulate_shukkai_v11.py` を現行コード（07-17 00:59改変後）で
  再実行し、公式 `outputs/v11_shukkai/climate_model_v11.npz` の**全22配列と
  ビット一致**を確認。summary.json の差は `earth_source` の説明文1箇所のみ
  （旧「accepted; 90.02%…」→ 新「provisional; 56.54%…」で、新の方が正確）。
  再実行成果物を公式として採用し、旧成果物は
  `outputs/v11_shukkai.pre-claude-20260717.bak/` と
  `outputs/shukkai_climate_v11.zip.pre-claude-20260717.bak` に退避
- **地雷6 対処済み**: `scripts/generate_v11_artifact_manifest.py` を新設し
  `reports/v11_artifact_manifest.tsv` を再生成（無引数=照合のみ / --write で更新）
- **地雷7 対処済み**: `evaluate_shukkai_v10_ablation.py` を main() ガード化
  （import は約0.8秒に。exec連鎖の区切り文字列は不変更）
- **地雷8 対処済み**: `evaluate_v11_season_phase_fix.py --adopt` は公式npz・
  summary・公式レポートをタイムスタンプ付き .bak に退避してから上書きする
- **地雷9 対処済み（帰属確定）**: `outputs/v11_oof_blend_sweep/summary.json` が一次
  ソース。「65.15%」は best_detailed（shallow 0.2 + base 0.9、詳細 65.1505%）を指す
  が、スイープ自身の選択基準 robust_score では best_robust（shallow 1.0 + base 0.9、
  詳細 65.1409%、robust 0.6781 > 0.6777）が勝つ。**次段階2で再現・比較する場合は
  best_robust（shallow 1.0 / base 0.9）を既定とし、best_detailed は参考値とする。**
  なお blend の base_physics 入力は下記のとおり HGB-OOF 場なので、このブレンドは
  「深XGB-OOF + 浅XGB-OOF + HGB-OOF」の純ML合成であり決定論物理は含まれない

### 重大な発見: base_earth_physics.npz は物理場ではない

SHA256 照合により `02_current_models/v11_earth/models/base_earth_physics.npz` は
`outputs/_precip_hgb_poisson_experiment/earth_precip_hgb_oof.npz` および
`outputs/_annual_precip_stack_experiment/earth_annual_stack_oof.npz` と**バイト同一**
（SHA256 2FFFDA2B…）。生成元は
`docs/codex_session_2026-07-16/work_scripts/precip_hgb_experiment.py`（git追跡外
アーカイブ）で、実体は:

- Tm/Tann = 地球観測 1991-2020 への **HistGradientBoosting 経度20°×5fold OOF 予測**
- Pm/P = 同 **HGB Poisson OOF 予測**を陸平均 730mm に再スケール
- K = その場への classify_koppen（c_boundary 0、highland 2800、tropical_monthly
  True、乾燥閾値は既定値でありv11configの0.94/0.54ではない）
- 観測の無いセル（小島嶼・海洋）は **0 のまま**（simulate出力との差の正体）

含意（本文書の旧記述の訂正を含む）:

1. 「物理基礎場のみ 64.88%」は**学習ゼロの決定論物理場の成績ではない**。それ自体が
   観測に学習した HGB の空間OOF成績である。「フルML(56.54%)が学習ゼロの基礎場に
   負ける」という要約は不正確で、正しくは「深いXGBoost回帰＋規則分類の配備
   パイプラインが、浅いHGBのOOF予測に負ける」
2. **訓練/配備の基礎場非対称**: Earth v11 の128特徴のうち base 系
   （base_temperature、log_base_monthly_precipitation ほか base["Tm"/"Pm"/"P"/"Tann"]
   由来）は、Earth学習・OOF診断では HGB-OOF場から、出界転用では
   simulate_core_v10（決定論物理）から計算される。**SST非対称（Fable査読の最優先
   懸念）より上流に、より大きい非対称が存在する。**本文書の「基礎場の生成法
   (simulate_core_v10)は同一なので『基礎場も非対称』と拡大解釈しないこと」という
   記述（raw JSON 由来）は**誤りだったので撤回する**
3. 次段階2「物理基礎場中心の再設計」は、この事実を前提に設計し直す必要がある
   （中心に据える「基礎場」が何であるべきかから）

再現性: `python scripts/generate_base_earth_physics.py`（照合のみ・無害）が凍結npz
とキーごとに比較して判定を出す。sklearn 1.9.0 / 経度fold・seed固定。

### 次段階1 閉ループ試験を同日実施（結果は別報告）

出界配備手順を Earth に適用した閉ループ試験と、物理基礎場で fold 再学習した
厳格OOF（次段階2ベースライン）を実施した。**配備構成の Earth 実測は詳細 46.1% /
大分類 67.1%（in-sample）、正直な転用精度見積もりは詳細 49.67% / 大分類 66.20%
（物理基礎場OOF）に更新**。SST寒冷重畳は全球には無害だが縁海沿岸帯で最大 −26.7pt。
詳細・再現手順は `reports/CLOSED_LOOP_EARTH_2026-07-17.md`。

## プロジェクト規約（AGENTS.md の絶対方針 — 要旨）

- 出界の地形を壊れたモデルに合わせて変更しない。先に地球で検証しモデル側を直す
- 全球平均8°C・地軸傾斜19.505°は帳尻合わせで変更禁止
- 出界の風土設定は「整合性監査仮説」であり、予測特徴量にも学習目標にも使わない
- 全球集計指標の改善だけでは採用しない（重点地域ゲート全通過が必須）— v10誤採用
  事故の再発防止
- 校正精度（89.46%）と転用精度（OOF 56.54%）を混同しない
