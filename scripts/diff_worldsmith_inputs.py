"""5.00 の入力セルを 8.00（Artifexian 原版）の既定値と突き合わせ、
「テンプレ既定のまま = 未設定」の項目を洗い出す。

行レイアウトが両版で一致するシートだけを対象にする（惑星/PLANET は 8.0 で
セルが移動しているため対象外 — そちらは reports/WORLDSMITH_AUDIT_2026-07-23.md
§4-2 に手作業の対応表がある）。

使い方:
    python scripts/diff_worldsmith_inputs.py <8.00のxlsxパス>

出力は UTF-8。Windows のコンソールで文字化けする場合は
    $env:PYTHONIOENCODING = "utf-8"
を設定するか、リダイレクトして読むこと。
"""
import sys
from pathlib import Path

import openpyxl

ROOT = Path(__file__).resolve().parents[1]
PATH_5 = ROOT / "01_source" / "The WorldSmith 5.00 -derle.xlsx"

# (5.00 のシート名, 8.00 のシート名) — 行レイアウトが一致するものだけ
PAIRS = [("銀河", "銀河"), ("TECTONICS", "TECTONICS"),
         ("恒星", "主星"), ("惑星系", "PLANETARY SYSTEM")]


def is_input(cell):
    """数式でない = ユーザーが編集しうる入力セル"""
    v = cell.value
    if v is None:
        return False
    if isinstance(v, str) and (v.startswith("=") or v == "ℹ"):
        return False
    return isinstance(v, (int, float)) or (isinstance(v, str) and len(v) < 40)


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python scripts/diff_worldsmith_inputs.py <8.00のxlsxパス>")
    wb5 = openpyxl.load_workbook(PATH_5, data_only=False)
    wb8 = openpyxl.load_workbook(sys.argv[1], data_only=False)

    for s5, s8 in PAIRS:
        ws5, ws8 = wb5[s5], wb8[s8]
        print(f"\n########## {s5}  vs  {s8} ##########")
        same, diff = [], []
        for row in ws5.iter_rows():
            for c in row:
                if not is_input(c):
                    continue
                o = ws8[c.coordinate].value
                if o is None or (isinstance(o, str) and o.startswith("=")):
                    continue
                # 純粋な訳語の違いはノイズなので落とす
                if isinstance(c.value, str) and isinstance(o, str):
                    continue
                (same if c.value == o else diff).append((c.coordinate, c.value, o))

        # 注意: 主星シートは 8.00 側が既に移植済みなので、ここでの「一致」は
        # 未設定ではなく「移植成功」を意味する（reports/WORLDSMITH_AUDIT_2026-07-23.md §3-1）
        note = "  ※主星は 8.00 側が移植済みのため一致=移植成功" if s8 == "主星" else ""
        print(f"-- 8.00 の既定値と一致（= 未設定の可能性）: {len(same)}{note}")
        for co, v, _ in same:
            print(f"   {co:>6}  {v!r}")
        print(f"-- 既定から変更済み（= 出界の値を入力済み）: {len(diff)}")
        for co, v, o in diff:
            print(f"   {co:>6}  5.00={v!r}   既定8.00={o!r}")


if __name__ == "__main__":
    main()
