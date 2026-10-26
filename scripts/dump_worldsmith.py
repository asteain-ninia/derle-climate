"""世界織機ブックの全セルを「数式 + 評価済み値」で書き出す。

用途: 5.00（出界の値入り・日本語版）と 8.00（Artifexian 原版・一部移植済み）を
      突き合わせて、演算の誤りと未設定項目を洗い出す。

使い方:
    python scripts/dump_worldsmith.py [8.00のxlsxパス] [出力先]

8.00 は `01_source/出界図・世界織機セット.zip` の中にあるので、先に展開すること。
既定の出力先は outputs/worldsmith_dump.txt（.gitignore 対象）。

所見は reports/WORLDSMITH_AUDIT_2026-07-23.md を参照。
"""
import sys
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
PATH_5 = ROOT / "01_source" / "The WorldSmith 5.00 -derle.xlsx"


def dump(path, label, out):
    out.write(f"===== {label} : {path} =====\n")
    wb_f = openpyxl.load_workbook(path, data_only=False)   # 数式
    wb_v = openpyxl.load_workbook(path, data_only=True)    # Excel が保存した評価済み値
    out.write("Sheets: " + repr(wb_f.sheetnames) + "\n")
    for sn in wb_f.sheetnames:
        ws_f, ws_v = wb_f[sn], wb_v[sn]
        out.write(f"\n--- Sheet: {sn} (dims={ws_f.dimensions}) ---\n")
        for row in ws_f.iter_rows():
            for cell in row:
                if cell.value is None:
                    continue
                v = ws_v[cell.coordinate].value
                is_formula = cell.data_type == "f" or (
                    isinstance(cell.value, str) and cell.value.startswith("=")
                )
                if is_formula:
                    out.write(f"{sn}!{cell.coordinate}\tFORMULA={cell.value}\tVALUE={v}\n")
                else:
                    out.write(f"{sn}!{cell.coordinate}\tRAW={cell.value!r}\n")
    out.write("\n\n")


def main():
    path_8 = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    dest = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "worldsmith_dump.txt"
    dest.parent.mkdir(parents=True, exist_ok=True)

    with open(dest, "w", encoding="utf-8") as out:
        dump(PATH_5, "WorldSmith 5.00", out)
        if path_8 and path_8.exists():
            dump(path_8, "WorldSmith 8.00", out)
        else:
            out.write("(8.00 は未指定または不在。zip から展開してパスを渡すこと)\n")

    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
