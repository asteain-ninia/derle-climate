#!/usr/bin/env bash
# ExoPlaSim の f2py 拡張（pyfft / pyfft991）を手動ビルドする（冪等）。
#
# 背景: ExoPlaSim 3.4.2 の pip インストールでは pyfft がビルドされず、
# 後処理（pyburn）が ModuleNotFoundError: No module named 'exoplasim.pyfft' で落ちる。
# numpy 2.x では f2py の distutils バックエンドが廃止され meson 必須になったため、
# meson/ninja を用意して明示的にビルドする。
#
# 実行: wsl -d Ubuntu-24.04 -u root -- bash /mnt/e/WORKSPACE/derle-climate/03_gcm_track/build_pyfft.sh
set -euo pipefail

VENV=/opt/gcm/venv
PKG="$(${VENV}/bin/python -c 'import exoplasim, os; print(os.path.dirname(exoplasim.__file__))')"
echo "package dir: ${PKG}"

echo "=== build backend (meson/ninja) ==="
"${VENV}/bin/pip" install -q meson ninja
# f2py は素の `meson` / `ninja` を PATH から呼ぶので venv/bin を通す必要がある
export PATH="${VENV}/bin:${PATH}"

cd "${PKG}"
for module in pyfft pyfft991; do
  if [ ! -f "${module}.f90" ]; then
    echo "skip ${module}: source not found"
    continue
  fi
  if "${VENV}/bin/python" -c "import exoplasim.${module}" 2>/dev/null; then
    echo "skip ${module}: already importable"
    continue
  fi
  echo "--- building ${module} ---"
  # f2py はカレントに .so を出す。パッケージ直下で実行するのでそのまま配置される。
  "${VENV}/bin/python" -m numpy.f2py -c "${module}.f90" -m "${module}" \
    --backend meson --quiet 2>&1 | tail -3
done

echo "=== verify ==="
"${VENV}/bin/python" - <<'PYEOF'
import importlib
for name in ("exoplasim.pyfft", "exoplasim.pyfft991"):
    try:
        importlib.import_module(name)
        print(f"{name}: OK")
    except Exception as error:
        print(f"{name}: FAILED ({error!r})")
PYEOF
