# 出界 v0.10 転用アブレーション（rift_trench）

| 変種 | ウィル乾燥帯 | デラドゥア沿岸乾燥帯 | デーレ乾燥帯 | シャンテリャ乾燥帯 | シャンテリャ年降水 |
|---|---:|---:|---:|---:|---:|
| v05_reconstructed_baseline | 47.7% | — | 12.7% | 23.3% | 908 mm |
| contract_classifier_only | 39.5% | 16.4% | 7.9% | 25.5% | 865 mm |
| temperature_v10 | 51.1% | 35.7% | 18.1% | 31.3% | 945 mm |
| temperature_plus_hydro_v10 | 68.4% | 37.6% | 28.7% | 63.8% | 533 mm |

`contract_classifier_only` は旧気温・旧降水場のまま、月降水単位と分類不変条件だけを修正。
`temperature_v10` は全球気温係数を追加。`temperature_plus_hydro_v10` はさらに全球水分輸送補正を追加。
地域別マスクや地域名はモデル入力に使っていない。
