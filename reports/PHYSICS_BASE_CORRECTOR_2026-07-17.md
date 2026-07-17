# 次段階2 第1ラウンド報告 — 物理基礎場補正器の再設計実験（2026-07-17）

`CLAUDE_FABLE_REVIEW_V11.md` 次段階2「物理基礎場を中心に、空間CVで学習する補正器へ
再設計」の第1ラウンド。閉ループ試験（`CLOSED_LOOP_EARTH_2026-07-17.md`）で確立した
ベースライン（物理基礎場特徴で fold 再学習した厳格OOF = 詳細 49.67% / 大分類 66.20%）
に対し、HGB基礎場時代に有効だった既存知見（浅い木・強正則化・残差学習・基礎場
ブレンド）を物理基礎場系に再適用して効果を測った。

- 全試験の条件: 経度60°×6fold・境界±15°緩衝の厳格空間OOF、
  基礎場 = `outputs/v11_physics_base_earth/base_earth_physics_deterministic.npz`
  （simulate_core_v10、Earth 14.2°C/23.44°/730mm/45反復）
- 再現:
  `python scripts/evaluate_v11_continuous_oof.py --buffer-deg 15 --base-npz <上記npz>
  [--profile shallow|conservative] [--target-mode base_residual]` と
  `python scripts/evaluate_v11_oof_blend.py --deep <深OOF npz> --shallow <浅OOF npz>
  --base <上記npz> --output-name v11_oof_blend_sweep_physics_base`

## 結果

| 構成 | 詳細 | 大分類 | 年降水RMSE | 位相中央値 |
| --- | ---: | ---: | ---: | ---: |
| deployed/absolute（ベースライン） | **49.67%** | 66.20% | 699mm | 0.66月 |
| shallow/absolute | 49.03% | 65.81% | 642mm | 0.51月 |
| conservative/absolute | 49.51% | **67.13%** | 660mm | 0.56月 |
| deployed/base_residual | 48.61% | 66.93% | 650mm | 0.68月 |
| ブレンド best_detailed（deep0.6+shallow0.4、**base 0.0**） | **50.20%** | 66.32% | 669mm | 0.57月 |
| ブレンド best_robust（deep0.9+shallow0.1、**base 0.0**） | 49.86% | 66.47% | 691mm | 0.63月 |
| 参考: HGB基礎場系の同型ブレンド | 65.15% | 79.3% | 454mm | 0.31月 |

一次データ: `outputs/v11_continuous_oof_custom_base_*/summary.json` と
`outputs/v11_oof_blend_sweep_physics_base/summary.json`

## 結論

1. **基礎場ブレンドは物理基礎場では効かない。** 121通りの重み掃引の最適が
   base_physics_weight = 0.0。HGB時代の +8.6pt（56.5→65.2%）は、混ぜていた
   「基礎場」自体が観測学習HGBのOOF予測器（単体64.9%）だったことによる。
   決定論物理場（単体では詳細40%相当）を混ぜると希釈にしかならない
2. **過学習抑制系（浅い木・強正則化・残差学習）もほぼ効かない。** 詳細は全て
   ベースライン以下（浅い木は降水RMSE・位相を改善するが分類は下がる）。
   HGB基礎場時代の「深さ8より4が良い」は物理基礎場系では再現しない
3. **第1ラウンドの到達点は詳細 50.20% / 大分類 66.3〜66.5%**（deep+shallow合成）。
   ベースラインから +0.5pt にとどまり、**性能は特徴（=決定論物理場）の情報量で
   律速されている**ことが確定的になった
4. worst_fold 詳細は 38% 前後で、空間的な弱点（経度帯による精度差）は未解消

## 次（第2ラウンド）の方向

補正器のチューニングは打ち止めにし、**決定論物理基礎場そのものの改良**へ移る:

- 海峡通水の整合チェックと霧・下層雲プロキシ（`CLOSED_LOOP_EARTH_2026-07-17.md`
  の設計メモ2件 — デラドゥア狭海の判定に直結）
- 物理場の弱点診断: Earth で物理基礎場の誤差が大きい経度帯・気候帯を特定し、
  v05物理（風・水蒸気輸送・SST）のどこを直すと転用精度に効くかを切り分ける
- 併走で次段階3（Earth特徴空間からの距離による信頼度レイヤ）— 数値を上げる前に
  「どこを信じてよいか」を出界の手がかり表へ添付できる
