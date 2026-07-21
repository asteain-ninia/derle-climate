#!/usr/bin/env bash
# 海洋熱拡散スキャンを安全に並列実行する（2026-07-21）。
#
# 教訓: 8CPU×3ジョブ = 24コア（全コア）で走らせたところ WSL ごと落ちた。
# OpenMPI は既定でビジーウェイト（spin）するため、コアを使い切ると OS に
# 割り当てが残らない。**4CPU×3ジョブ = 12コア**に抑え、さらに idle 時は
# 譲るよう指示する。T21では 4CPU(83.6s/年) と 8CPU(79.1s/年) の差は小さい。
set -uo pipefail

REPO=/mnt/e/WORKSPACE/derle-climate
PY=/opt/gcm/venv/bin/python
YEARS="${YEARS:-30}"
NCPUS="${NCPUS:-4}"

export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_mpi_yield_when_idle=1   # ビジーウェイトを止める

for K in 1e3 1e4 5e4; do
  echo "=== launching hdiffk=${K} (ncpus=${NCPUS}) ==="
  "${PY}" "${REPO}/03_gcm_track/scan_ocean_diffusion.py" \
      --hdiffk "${K}" --years "${YEARS}" --ncpus "${NCPUS}" \
      > "/tmp/scan_${K}.log" 2>&1 &
  sleep 30   # コンパイル・初期化の衝突を避ける
done

wait
echo "=== all scans finished ==="
for K in 1e3 1e4 5e4; do
  echo "--- ${K} ---"
  tail -2 "/tmp/scan_${K}.log"
done
