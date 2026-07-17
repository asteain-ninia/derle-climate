# derle-climate — 出界（デーレ世界の惑星）気候モデル

架空惑星「出界」の地図・惑星条件から、説明可能・再現可能な気候モデルを構築する
プロジェクト。最終目標は河川・農業生産力・文明発祥地・交易路・侵攻回廊の推定への接続。

2026-07-17 に Codex セッションから引き継ぎ（経緯と全調査結果は
`docs/TAKEOVER_AUDIT_2026-07-17.md` — **未対処の地雷リストがあるので必読**）。

**現況: 2026-07-17 にモデル開発を凍結**（ユーザー決定・独立レビュー賛同）。
公式図の定義・読み方の規則・再開時の選択肢は `reports/FREEZE_2026-07-17.md` が最上位。

## 読む順序

0. `reports/FREEZE_2026-07-17.md` — **凍結宣言。公式図と読み方の規則（現況の最上位）**
1. `docs/TAKEOVER_AUDIT_2026-07-17.md` — 現況・地雷・環境（引き継ぎ監査、最新）
2. `AGENTS.md` — プロジェクト規約（絶対方針。Codex時代の文書だが規約は現役）
3. `reports/HANDOFF_STATUS_2026-07-16.md` — 数値の一次ソース
4. `reports/CLAUDE_FABLE_REVIEW_V11.md` — Fable査読と次段階5項目の定義元
5. `reports/CLOSED_LOOP_EARTH_2026-07-17.md` — 次段階1実施済み。**転用精度の現在の
   正は詳細 ~50% / 大分類 ~66%**（56.54%はHGB基礎場依存の楽観値と判明）
6. `reports/PHYSICS_BASE_CORRECTOR_2026-07-17.md` — 次段階2第1・2aラウンド済み。
   補正器チューニングと帯状較正は頭打ち（最良50.20%）。律速は物理場の経度方向構造
7. `reports/CONFIDENCE_LAYER_2026-07-17.md` — 次段階3の1°版済み。地域信頼度は
   ルティア>デーレ>ウィル>シャンテリャ≫デラドゥア沿岸（在圏1.4%、判定不能域扱い）
8. `reports/DELADUA_ANALOGS_2026-07-17.md` — 判定不能域の代替手段（部分類似推論）。
   デラドゥア沿岸は「南腕乾燥・中部雨陰性半乾燥・北部冷湿」のセグメント分割を支持
9. `reports/HYBRID_CLIMATE_2026-07-17.md` — ML×部分類似のハイブリッド統合気候図。
   判定被覆65%。地図ラベル由来の暫定16地域の判定表つき（座標は目測・要修正前提）

**注意: `00_read_me/` と `README.md` の現況記述は古い**（v0.5〜v0.6時代／17ゲート
時代のスナップショット）。規約・惑星パラメータの参照はよいが、進捗の把握には使わない。

## 絶対方針（AGENTS.md 要旨）

- 出界の地形・設定を壊れたモデルに合わせない。地球で検証してモデル側を直す
- 全球平均気温 8°C・地軸傾斜 19.505° は帳尻合わせで変更禁止
- 出界の風土設定は監査仮説。学習の特徴量にも目標にも使わない
- 全球集計指標だけで採用しない。重点地域ゲート全通過が必須（v10誤採用事故の教訓）
- 校正精度（全球89.46%）と転用精度（厳格OOF 56.54%）を混同しない

## 実行

- Python 3.12（グローバル環境）+ xgboost 3.3.0、GPU（RTX 4080）前提。
  XGBoost系スクリプトは cuda 既定
- テスト: `python -m pytest tests -q`（46件、2026-07-17時点全PASS。公式OOF記録
  56.54%はガードテストで固定済み — 意図的に更新する場合はテストも書き換える）
- 公式OOFの再現: `python scripts/evaluate_v11_continuous_oof.py --buffer-deg 15`
  （**既定の24.0では公式記録56.54%を再現できない**。`--adopt-report` は公式記録を
  上書きするので通常付けない）
- `evaluate_v11_season_phase_fix.py --adopt` は公式npz等を .bak 退避してから上書き

## 引き継ぎ由来の構造メモ

- 物理エンジンは v05 → v10 → v11 の3段 exec 連鎖で注入される
  （`02_current_models/v05_shukkai/simulate_climate_v05.py` が本体）。
  区切りコメントの編集は4系統を連鎖崩壊させる
- `02_current_models/v11_earth/models/base_earth_physics.npz` の再生成は
  `scripts/generate_base_earth_physics.py`（既定は照合のみ・上書きしない）。
  **この「基礎場」は決定論物理ではなく、地球観測に学習した HGB の経度5fold OOF
  予測**（詳細と含意は TAKEOVER_AUDIT の「追記 2026-07-17」参照）。出界側の基礎場
  は simulate_core_v10（決定論物理）で、訓練/配備が非対称
- git は成果物を運べない（.gitignore で outputs/*・data/raw/* 除外、npz/png/zip は
  LFS）。このディレクトリの物理コピーだけが完全なバックアップになる
- `docs/codex_session_2026-07-16/` は Codex セッションの成果報告・図・実験スクリプト
  のアーカイブ（git 追跡外）。原本は
  `C:\Users\asteain-ninia\Documents\Codex\2026-07-16\files-mentioned-by-the-user-codex\`
  に保存（勝手に消さない）
