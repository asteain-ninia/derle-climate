#!/usr/bin/env bash
# セッションから切り離してGCMランを起動する（2026-07-21）。
#
# 背景: ランを `wsl ... python ...` の形で起動すると、**Claude Code のセッションが
# 落ちた時点でプロセスごと死ぬ**（実際に T42 が33/60年で失われた）。
# setsid + nohup で親から切り離し、リロード・セッション終了に耐えるようにする。
#
# 使い方:
#   bash detach.sh <ログ名> <pythonスクリプト> [引数...]
# 例:
#   bash detach.sh t42_resume run_earth_spinup.py --mode minimal --resolution T42 \
#        --years 60 --ncpus 8 --hdiffk 1e4 --suffix _T42
#
# 状態確認:  bash detach.sh --status
# 停止:      bash detach.sh --stop <ログ名>
set -uo pipefail

GCM=/opt/gcm
PY="${GCM}/venv/bin/python"
DIR=/mnt/e/WORKSPACE/derle-climate/03_gcm_track
LOGDIR="${GCM}/logs"
mkdir -p "${LOGDIR}"

if [ "${1:-}" = "--status" ]; then
  echo "=== detached runs ==="
  for pid in "${LOGDIR}"/*.pid; do
    [ -e "$pid" ] || continue
    name=$(basename "$pid" .pid)
    p=$(cat "$pid")
    if kill -0 "$p" 2>/dev/null; then
      echo "  ${name}: RUNNING (pid ${p})"
    else
      echo "  ${name}: finished"
    fi
    tail -1 "${LOGDIR}/${name}.log" 2>/dev/null | sed 's/^/      /'
  done
  echo "plasim procs: $(ps aux | grep -c '[m]ost_plasim')"
  exit 0
fi

if [ "${1:-}" = "--stop" ]; then
  name="${2:?need a log name}"
  p=$(cat "${LOGDIR}/${name}.pid" 2>/dev/null || echo "")
  [ -n "$p" ] && kill -- "-$p" 2>/dev/null; kill "$p" 2>/dev/null
  pkill -f most_plasim
  echo "stopped ${name}"
  exit 0
fi

NAME="${1:?need a log name}"; shift
SCRIPT="${1:?need a python script}"; shift

export OMPI_ALLOW_RUN_AS_ROOT=1
export OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
export OMPI_MCA_mpi_yield_when_idle=1

setsid nohup "${PY}" "${DIR}/${SCRIPT}" "$@" \
    > "${LOGDIR}/${NAME}.log" 2>&1 < /dev/null &
echo $! > "${LOGDIR}/${NAME}.pid"
sleep 2
echo "launched ${NAME} (pid $(cat "${LOGDIR}/${NAME}.pid")), log: ${LOGDIR}/${NAME}.log"
echo "セッションが落ちても走り続けます。確認は: bash detach.sh --status"
