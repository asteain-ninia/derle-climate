# 03_gcm_track — 簡易GCM（ExoPlaSim）独立トラック

凍結宣言（`reports/FREEZE_2026-07-17.md`）の再開選択肢2「簡易GCM置換」を、
**既存モデルから独立したトラック**として進めるための領域（ユーザー指示 2026-07-20
「③については既存モデルとは独立に進められるようにしてください」）。

## 独立性の規約（厳守）

1. **凍結資産に触れない**: `02_current_models/`・`outputs/v11_*`・`config/v11_*.json`・
   `reports/*_2026-07-1*.md` は読むだけ。書き込み・再生成をしない
2. **exec連鎖に触れない**: v05→v10→v11 の区切りコメント文字列は本トラックの
   コードから一切参照しない（地形の読み出しは `data/processed/*.npz` から直接行う）
3. **実行環境も分離**: 本体は WSL2 Ubuntu 24.04 の `/opt/gcm/venv`。
   Windows 側 Python 3.12 グローバル環境には何も追加しない
4. **成果物も分離**: `outputs/gcm_*` にのみ書く
5. **接点は成果物レベルのみ**: 既存モデルとの比較は「完成した気候図同士」でのみ行う

## 構成

```
03_gcm_track/
  README.md              この文書
  setup_wsl.sh           WSL側の依存導入（apt + venv + exoplasim）
  smoke_earth.py         地球設定の最小ラン（環境の動作確認）
  export_shukkai_surface.py  出界地形 → ExoPlaSim 入力（Windows側で実行）
```

## 現況（2026-07-21 時点）

- WSL2 + Ubuntu 24.04.4 LTS 導入済み（24コア / 31GB RAM / 955GB空き）
- gfortran 13.3.0 / mpich / netCDF-Fortran 4.5.4 導入済み
- ExoPlaSim: `/opt/gcm/venv` に導入（`setup_wsl.sh` 参照）

## 撤去手順（不要になったら）

```
wsl --unregister Ubuntu-24.04     # Linux環境ごと削除
```
Windows 側には何も残らない（本ディレクトリと outputs/gcm_* を消せば完全撤去）。

## 惑星条件（出界・変更禁止のもの）

| 項目 | 値 | 根拠 |
| --- | --- | --- |
| 全球平均気温 | 8.0°C | AGENTS.md 絶対方針（帳尻合わせ禁止） |
| 地軸傾斜 | 19.505° | 同上 |
| 陸域平均降水 | 690mm | v11 の惑星拘束 |
| 自転周期・半径・重力 | 地球同等 | `config/v11_shukkai.json` に別条件の記載なし |

**注意**: GCM は全球平均気温を「結果として」出す。8.0°C は入力ではなく**検証目標**で
あり、合わない場合に地形や設定をいじってはならない（AGENTS.md）。合わない事実の方を
報告する。
