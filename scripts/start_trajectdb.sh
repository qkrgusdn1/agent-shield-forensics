#!/usr/bin/env bash
# Start (or stop) a local loopback TrajectDB server for Agent Shield Forensics.
#
#   bash scripts/start_trajectdb.sh                 # install binary if needed, start on 127.0.0.1:4318
#   bash scripts/start_trajectdb.sh --data DIR --port 4318
#   bash scripts/start_trajectdb.sh --stop
#   bash scripts/start_trajectdb.sh --install-only
#
# Requires: curl, tar, bash. Installs the official prebuilt binary from
# github.com/future-agi/trajectdb (Apache-2.0) into .tools/bin.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VERSION="${TRAJECTDB_VERSION:-v1.14.2}"
PORT="${TRAJECTDB_PORT:-4318}"
DATA_DIR="${TRAJECTDB_DATA:-$ROOT/.tdb_data}"
BIN_DIR="${TRAJECTDB_BIN_DIR:-$ROOT/.tools/bin}"
TMP_DIR="${TRAJECTDB_TMP_DIR:-$ROOT/.tools/tmp}"
PID_FILE="$DATA_DIR/trajectdb.pid"
MODE="start"

while [ $# -gt 0 ]; do
  case "$1" in
    --data) DATA_DIR="$2"; PID_FILE="$DATA_DIR/trajectdb.pid"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --stop) MODE="stop"; shift ;;
    --install-only) MODE="install"; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

find_binary() {
  if [ -x "$BIN_DIR/trajectdb" ]; then echo "$BIN_DIR/trajectdb"; return 0; fi
  if command -v trajectdb >/dev/null 2>&1; then command -v trajectdb; return 0; fi
  return 1
}

install_binary() {
  mkdir -p "$BIN_DIR" "$TMP_DIR"
  echo "==> Installing TrajectDB $VERSION into $BIN_DIR (prebuilt binary, SHA-256 verified)"
  local tmp_script
  tmp_script="$(mktemp "$TMP_DIR/install.XXXXXX.sh")"
  curl -fsSL "https://raw.githubusercontent.com/future-agi/trajectdb/${VERSION}/scripts/install.sh" -o "$tmp_script"
  TMPDIR="$TMP_DIR" INSTALL_DIR="$BIN_DIR" TRAJECTDB_VERSION="$VERSION" bash "$tmp_script"
  rm -f "$tmp_script"
}

stop_server() {
  if [ -f "$PID_FILE" ]; then
    local pid
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      sleep 1
      echo "stopped TrajectDB (pid $pid)"
    fi
    rm -f "$PID_FILE"
  else
    echo "no pid file at $PID_FILE (server not started by this script?)"
  fi
}

if [ "$MODE" = "stop" ]; then stop_server; exit 0; fi

BIN="$(find_binary || true)"
if [ -z "$BIN" ]; then
  install_binary
  BIN="$BIN_DIR/trajectdb"
fi
"$BIN" --version
if [ "$MODE" = "install" ]; then exit 0; fi

if curl -fsS -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "TrajectDB is already running at http://127.0.0.1:${PORT}"
  exit 0
fi

mkdir -p "$DATA_DIR"
LOG_FILE="$DATA_DIR/trajectdb.log"
echo "==> Starting TrajectDB on 127.0.0.1:${PORT} (data: $DATA_DIR, log: $LOG_FILE)"
nohup "$BIN" serve \
  --data "$DATA_DIR" \
  --bind "127.0.0.1:${PORT}" \
  --grpc-bind 127.0.0.1:4317 \
  --pg-bind 127.0.0.1:5432 \
  --clickhouse-tcp-port 9000 \
  --health-bind 127.0.0.1:8081 \
  --wal-fsync-every 1 >"$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"

for _ in $(seq 1 40); do
  if curl -fsS -m 2 "http://127.0.0.1:${PORT}/readyz" >/dev/null 2>&1; then
    echo "TrajectDB ready: http://127.0.0.1:${PORT}  (pid $(cat "$PID_FILE"))"
    echo "  export TRAJECTDB_URL=http://127.0.0.1:${PORT}"
    exit 0
  fi
  sleep 0.5
done
echo "TrajectDB did not become ready; see $LOG_FILE" >&2
tail -20 "$LOG_FILE" >&2 || true
exit 1
