#!/usr/bin/env bash
# WSL2 Ubuntu 側の ExoPlaSim 環境構築（冪等）。
# 実行: wsl -d Ubuntu-24.04 -u root -- bash /mnt/e/WORKSPACE/derle-climate/03_gcm_track/setup_wsl.sh
set -euo pipefail

GCM_ROOT=/opt/gcm
VENV="${GCM_ROOT}/venv"

echo "=== apt dependencies ==="
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq \
  build-essential gfortran libnetcdff-dev netcdf-bin mpich \
  python3-pip python3-venv >/dev/null

echo "gfortran: $(gfortran --version | head -1)"
echo "mpif90:   $(mpif90 --version | head -1)"
echo "netcdff:  $(nf-config --version)"

echo "=== python venv ==="
mkdir -p "${GCM_ROOT}"
if [ ! -d "${VENV}" ]; then
  python3 -m venv "${VENV}"
fi
"${VENV}/bin/pip" install -q --upgrade pip setuptools wheel
"${VENV}/bin/pip" install -q exoplasim netCDF4 numpy scipy matplotlib

echo "=== verify ==="
"${VENV}/bin/python" - <<'PYEOF'
import exoplasim
import numpy
import netCDF4
print("exoplasim:", getattr(exoplasim, "__version__", "installed"))
print("numpy:", numpy.__version__)
print("netCDF4:", netCDF4.__version__)
print("exoplasim path:", exoplasim.__file__)
PYEOF

echo "=== done ==="
