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

# **逐次実行**にする。並列にすると、前段のジョブが生き残ったまま次を足してしまう
# 事故（プロセス9個・負荷31）が起きた。1ケース30年で約40分、3件で約2時間。
# 待ち時間は伸びるが、WSLごと落ちて全部やり直すよりはるかに速い。
for K in 1e3 1e4 5e4; do
  echo "=== hdiffk=${K} (ncpus=${NCPUS}) started at $(date -u +%H:%M:%S) ==="
  "${PY}" "${REPO}/03_gcm_track/scan_ocean_diffusion.py" \
      --hdiffk "${K}" --years "${YEARS}" --ncpus "${NCPUS}" \
      > "/tmp/scan_${K}.log" 2>&1
  echo "--- ${K} done: $(tail -1 "/tmp/scan_${K}.log") ---"
done

echo "=== all scans finished ==="
