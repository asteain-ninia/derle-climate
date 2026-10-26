"""ランの暦をネームリストから読む共通定義（2026-07-23）.

**なぜ必要か**: `SECONDS_PER_YEAR = 86400*360` が6ファイルにハードコードされていた。
ExoPlaSim の `N_DAYS_PER_YEAR` は namelist 可変で、しかも `configure()` は
`rotationperiod != 1.0` を渡すと**黙って書き換える**（出界の自転1.186日では300になる）。
定数を各所に焼き込むと、**モデルではなく物差しの側から地球が漏れる**。

暦の1日は 86400 秒に固定（`calmod.f90`）なので、`N_DAYS_PER_YEAR` は
「1年が地球日で何日か」を意味する。

用途:
    from run_calendar import run_seconds_per_year
    spy = run_seconds_per_year(run_dir)         # そのランの1年の秒数
    p_mm_per_year = pr_m_per_s * spy * 1000.0   # 月別なら /12
"""

from __future__ import annotations

from pathlib import Path

SECONDS_PER_DAY = 86400.0
EARTH_YEAR_DAYS = 365.2422  # 地球年正規化に使う（Köppen 閾値は地球年較正）
MM_PER_M = 1000.0


def read_days_per_year(run_dir: Path | str, default: float = 360.0) -> float:
    """`plasim_namelist` の N_DAYS_PER_YEAR を読む。無ければ default（従来値360）."""
    path = Path(run_dir) / "plasim_namelist"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            stripped = line.strip()
            if stripped.upper().startswith("N_DAYS_PER_YEAR"):
                try:
                    return float(stripped.split("=", 1)[1].strip())
                except (IndexError, ValueError):
                    break
    return default


def run_seconds_per_year(run_dir: Path | str, default_days: float = 360.0) -> float:
    return read_days_per_year(run_dir, default_days) * SECONDS_PER_DAY


def earth_year_scale(run_dir: Path | str, default_days: float = 360.0) -> float:
    """惑星年あたりの量を**地球年あたり**へ直す係数.

    Köppen の乾燥閾値（P_ann を T の1次関数と比べる式）や 10/18°C 判定は
    **地球年で較正された経験式**なので、年長の違う惑星では降水を
    「地球年あたりの率」に正規化してから当てる（系外惑星Köppenの標準的な扱い）。
    気温には年長依存がないのでそのまま。
    """
    return EARTH_YEAR_DAYS / read_days_per_year(run_dir, default_days)
