"""reports/v11_artifact_manifest.tsv の再生成（2026-07-17 引き継ぎ監査 地雷6 対応）.

旧マニフェスト（2026-07-16 19:31）は、その後の季節位相修正の採用（07-17 00:34）で
全成果物が再生成されたため SHA256 が 6 件とも不一致になっていた。本スクリプトは
現在のディスク上の成果物からマニフェストを作り直す。

既定は照合のみ（無引数・上書きなし）。--write で TSV を書き換える。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "reports" / "v11_artifact_manifest.tsv"
ARTIFACTS = (
    "outputs/earth_climate_v11.zip",
    "outputs/shukkai_climate_v11.zip",
    "outputs/shukkai_climate_v11_highres.zip",
    "reports/earth_validation_v11.json",
    "outputs/v11_shukkai_highres/summary.json",
    "outputs/v11_shukkai_highres/climate_model_v11_05deg.npz",
)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def current_rows() -> list[tuple[str, int, str]]:
    rows = []
    for relative in ARTIFACTS:
        path = ROOT / relative
        if not path.exists():
            raise FileNotFoundError(f"成果物が見つからない: {relative}")
        rows.append((relative, path.stat().st_size, sha256_of(path)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate or check the v11 artifact manifest")
    parser.add_argument("--write", action="store_true", help="TSV を実際に書き換える（既定は照合のみ）")
    args = parser.parse_args()

    rows = current_rows()
    recorded: dict[str, tuple[int, str]] = {}
    manifest_parse_error: str | None = None
    if MANIFEST_PATH.exists():
        try:
            for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines()[1:]:
                if line.strip():
                    path, size, digest = line.split("\t")
                    recorded[path] = (int(size), digest)
        except ValueError as error:
            # 壊れたTSVでも --write での再生成は続行できるようにする
            manifest_parse_error = f"既存TSVを解釈できないため全行を不一致扱い: {error}"
            recorded = {}

    status = {
        relative: (
            "match"
            if recorded.get(relative) == (size, digest)
            else f"MISMATCH (recorded {recorded.get(relative)})"
        )
        for relative, size, digest in rows
    }
    if args.write:
        lines = ["path\tbytes\tsha256"]
        lines.extend(f"{relative}\t{size}\t{digest}" for relative, size, digest in rows)
        MANIFEST_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output = {"written": args.write, "manifest": MANIFEST_PATH.relative_to(ROOT).as_posix(), "status": status}
    if manifest_parse_error is not None:
        output["manifest_parse_error"] = manifest_parse_error
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
