from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from matplotlib.font_manager import FontProperties, findfont


def load_config(project_root: Path, relative_path: str) -> dict[str, Any]:
    path = project_root / relative_path
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def japanese_font_properties() -> tuple[FontProperties, FontProperties]:
    """Return regular/bold Japanese fonts without OS-specific absolute paths."""
    for family in (
        "Noto Sans CJK JP",
        "Yu Gothic",
        "YuGothic",
        "Meiryo",
        "IPAexGothic",
    ):
        regular = FontProperties(family=family)
        try:
            findfont(regular, fallback_to_default=False)
        except ValueError:
            continue
        return regular, FontProperties(family=family, weight="bold")
    return FontProperties(), FontProperties(weight="bold")

