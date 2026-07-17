# 地球観測ラスター評価

観測正解は Beck et al. (2023) Köppen–Geiger Figshare v2（2026-01-14訂正版、1991–2020、1°）。
気温・降水は同データセットの観測ベース月別 climatology、標高比較は NOAA ETOPO 2022 を使用する。

> 判定: **REJECTED**。全球集計値ではなく、全ての重点地域ゲートを通過して初めて採用する。

| 指標 | v06 | v07 | v08 | v09 | v10 |
|---|---:|---:|---:|---:|---:|
| 15分類 面積重み付き一致率 | 23.93% | 24.35% | 24.06% | 23.58% | 34.19% |
| 15分類 Macro F1 | 20.72% | 20.16% | 21.43% | 21.20% | 29.64% |
| 大区分 面積重み付き一致率 | 55.85% | 56.68% | 57.68% | 56.77% | 61.56% |
| 大区分 Macro F1 | 53.79% | 54.37% | 56.29% | 56.01% | 60.39% |
| 気候境界 対称平均距離 km | 230.9 | 224.8 | 243.5 | 239.6 | 189.4 |
| 年平均気温 RMSE °C | 8.1 | 8.1 | 7.0 | 7.6 | 4.1 |
| 年降水量 RMSE mm | 720.8 | 720.8 | 757.6 | 752.7 | 760.7 |
| 標高 RMSE m | 718.0 | 718.0 | 0.0 | 0.0 | 0.0 |

## v10 重点地域

| 地域 | 15分類一致率 | 観測上位 | 予測上位 |
|---|---:|---|---|
| サハラ | 68.3% | HD 98.0%, HS 1.1%, MS 0.6% | HD 67.7%, HS 19.0%, MS 7.1% |
| 西サハラ | 87.4% | HD 100.0%, RF 0.0%, MO 0.0% | HD 87.4%, HS 10.6%, CD 1.0% |
| アラビア半島 | 20.3% | HD 90.3%, HS 4.5%, SV 2.1% | MS 19.8%, HD 18.9%, HS 18.0% |
| コンゴ盆地 | 18.2% | SV 70.1%, RF 14.8%, MO 14.5% | MS 39.2%, MO 33.9%, HS 10.6% |
| アマゾン盆地 | 23.2% | RF 40.5%, MO 32.9%, SV 23.8% | MO 62.9%, RF 17.9%, MS 10.4% |
| 豪州内陸 | 36.8% | HD 59.1%, HS 24.0%, SV 9.1% | HD 38.9%, HS 28.1%, MS 13.4% |
| カリフォルニア | 30.9% | MS 28.3%, CS 23.3%, HD 19.5% | MS 47.8%, BC 20.7%, CS 9.3% |
| 地中海域 | 37.0% | HD 29.9%, MS 28.2%, MW 19.4% | MW 22.1%, CS 21.0%, MS 18.1% |
| バルカン | 37.9% | TC 40.5%, MW 35.5%, MS 24.1% | TC 26.9%, MW 23.2%, CS 23.0% |
| ヨーロッパ・ロシア | 30.5% | BC 54.5%, TC 32.1%, CS 6.9% | CS 32.0%, TU 26.1%, TC 21.1% |
| 西シベリア | 22.7% | BC 55.3%, TC 42.8%, TU 1.1% | CS 61.7%, TC 20.3%, TU 14.3% |
| 南部・東部シベリア | 19.3% | BC 70.9%, TC 17.9%, CS 7.6% | CS 53.5%, TU 22.9%, BC 14.6% |
| 東アジア | 17.2% | MW 38.7%, TC 30.4%, CS 14.0% | CS 29.9%, MS 23.8%, CD 15.3% |
| 米国南東部 | 1.7% | MW 98.3%, MO 1.7%, RF 0.0% | MS 70.2%, HS 16.4%, CS 8.6% |
| ナミブ | 27.2% | HD 63.3%, HS 35.4%, CD 1.3% | CD 46.2%, HD 34.0%, HS 8.1% |
| アタカマ | 18.5% | CD 77.7%, CS 12.3%, HD 3.3% | TU 41.3%, IC 21.8%, CD 21.7% |

## 受入ゲート

| 条件 | 結果 |
|---|---|
| `detailed_accuracy_at_least_70pct` | FAIL |
| `precipitation_rmse_not_worse` | FAIL |
| `sahara_arid_dominant` | PASS |
| `western_sahara_arid_dominant` | PASS |
| `europe_russia_tc_bc_majority` | FAIL |
| `west_siberia_tc_bc_dominant` | FAIL |
| `south_east_siberia_tc_bc_dominant` | FAIL |
| `arabia_arid_majority` | FAIL |
| `congo_tropical_majority` | FAIL |
| `amazon_tropical_majority` | PASS |
| `australia_interior_arid_majority` | FAIL |
| `namib_arid_dominant` | PASS |
| `atacama_precipitation_dry_and_calibrated` | FAIL |
| `east_asia_humid_majority` | FAIL |
| `us_southeast_humid_majority` | FAIL |
| `california_summer_dry_present` | PASS |
| `mediterranean_summer_dry_present` | FAIL |

## 注意

- 15分類は観測30 Köppen–Geigerクラスを本プロジェクトの15コードへ事前定義で集約した比較。
- 大区分Hはモデル独自の高山帯ALで、観測側に対応クラスがないため予測時は誤差として扱う。
- 地域は `config/earth_regions.geojson` の監査用暫定ポリゴン。政治境界・自然地域の厳密境界ではない。
- v0.6/v0.7は疑似標高、v0.8はETOPO 2022へ置換、v0.9は温度関数namespace事故だけを追加修正した比較。
- v0.10は地域ラベル・観測点目標・気候区分を使わず、全球の物理特徴だけで気温を空間ホールドアウト校正した候補。
- v0.6の月降水は単位契約が壊れているため、月別降水誤差は計算しない。
- データ: [Beck et al. Figshare v2](https://doi.org/10.6084/m9.figshare.21789074.v2)、[NOAA ETOPO 2022](https://doi.org/10.25921/fd45-gt74)。
