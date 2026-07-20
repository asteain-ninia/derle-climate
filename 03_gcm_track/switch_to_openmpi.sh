#!/usr/bin/env bash
# ExoPlaSim を OpenMPI でビルドし直す（2026-07-21）。
#
# 背景: ExoPlaSim の run スクリプトは mpiexec に `--use-hwthread-cpus` を渡すが、
# これは **OpenMPI 固有のフラグ**。MPICH の mpiexec は引数エラーで即死するため、
# ncpus>1 の実行が全て失敗する（1CPU実行は成功していた）。
#
# 実行: wsl -d Ubuntu-24.04 -u root -- bash /mnt/e/WORKSPACE/derle-climate/03_gcm_track/switch_to_openmpi.sh
set -euo pipefail

VENV=/opt/gcm/venv
export DEBIAN_FRONTEND=noninteractive

echo "=== swap MPICH -> OpenMPI ==="
apt-get install -y -qq openmpi-bin libopenmpi-dev >/dev/null
# update-alternatives で mpi 実装を OpenMPI に切り替える（両方入っている場合の既定を決める）
if update-alternatives --list mpi >/dev/null 2>&1; then
  OPENMPI_F90="$(update-alternatives --list mpi 2>/dev/null | grep -i openmpi | head -1 || true)"
  [ -n "${OPENMPI_F90}" ] && update-alternatives --set mpi "${OPENMPI_F90}" || true
fi
if update-alternatives --list mpirun >/dev/null 2>&1; then
  OPENMPI_RUN="$(update-alternatives --list mpirun 2>/dev/null | grep -i openmpi | head -1 || true)"
  [ -n "${OPENMPI_RUN}" ] && update-alternatives --set mpirun "${OPENMPI_RUN}" || true
fi

echo "mpif90: $(mpif90 --version 2>/dev/null | head -1)"
echo "mpiexec: $(mpiexec --version 2>&1 | head -1)"
mpiexec --version 2>&1 | grep -qi 'open' && echo "OpenMPI active" || echo "WARNING: OpenMPI not active"

echo "=== rebuild ExoPlaSim binaries against OpenMPI ==="
PKG="$(${VENV}/bin/python -c 'import exoplasim, os; print(os.path.dirname(exoplasim.__file__))')"
# 既存の並列バイナリを消してから再ビルドさせる（逐次版 p1 は残す）
find "${PKG}/plasim/run" -name 'most_plasim_*_p[2-9]*.x' -delete 2>/dev/null || true
find "${PKG}/plasim/run" -name 'most_plasim_*_p1[0-9]*.x' -delete 2>/dev/null || true

# OpenMPI を root で走らせるための既定（WSL では root 実行が普通なので必要）
cat > /etc/profile.d/openmpi-root.sh <<'EOF'
export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
EOF
chmod +x /etc/profile.d/openmpi-root.sh

echo "=== done (binaries rebuild lazily on next Model(ncpus=N)) ==="
