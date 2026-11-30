#!/usr/bin/env bash
# Run N evaluator episodes against a policy, then stop everything and show the records.
#
#   OMNI_KIT_ACCEPT_EULA=YES bash eval/run_batch.sh N POLICY_CMD
#
# POLICY_CMD is a shell command started with ECM27_EVAL_ENDPOINT=127.0.0.1:$PORT. Shortcuts:
# "example" = official example client; "stub" = our client holding the arms still (sanity checks).
# Options (environment variables): DEVICE [cpu] or cuda:0, EPISODE_MINUTES [unset = official
# 300 min] for short sanity episodes, PORT [50000], SERVER_START_TIMEOUT_S [1800, first Isaac
# start compiles shaders], POLL_S [10], STOP_GRACE_S [120, lets the server finish its videos].
# An episode counts as finished when the server writes its score.json.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
SIM_DIR="${SIM_DIR:-$WORKSPACE/ecm2027_sim_track}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_SERVER="${RUN_SERVER:-$REPO_DIR/eval/run_server.sh}"  # tests point this at a fake server
DEVICE="${DEVICE:-cpu}"
EPISODE_MINUTES="${EPISODE_MINUTES:-}"
PORT="${PORT:-50000}"
SERVER_START_TIMEOUT_S="${SERVER_START_TIMEOUT_S:-1800}"
POLL_S="${POLL_S:-10}"
STOP_GRACE_S="${STOP_GRACE_S:-120}"

usage() { sed -n '2,12p' "$0"; }
if [[ $# -ne 2 ]]; then usage >&2; exit 1; fi
n="$1"
policy_cmd="$2"
if [[ ! "$n" =~ ^[1-9][0-9]*$ ]]; then
  printf 'error: N must be a positive whole number of episodes, got %q\n' "$n" >&2
  exit 1
fi
case "$policy_cmd" in
  example)  # official example client: zero 19-value actions, arms sent to (0,0,0)
    policy_cmd="cd '$SIM_DIR' && PYTHONPATH='$SIM_DIR' '$SIM_DIR/.venv/bin/python' -u examples/policy_docker/example_policy.py" ;;
  stub)  # our client with policy/stub_policy.py: arms held at the demo start pose, wheels zero.
    # Both repos have a top-level "policy" package; ours must come first on PYTHONPATH.
    policy_cmd="DORAEMON_POLICY=stub PYTHONPATH='$REPO_DIR:$SIM_DIR' '$SIM_DIR/.venv/bin/python' -u '$REPO_DIR/docker/policy_client.py'" ;;
esac

record_dir="$WORKSPACE/eval_result/$(date -u +%Y%m%dT%H%M%SZ)_batch${n}_${DEVICE//:/}"
mkdir -p "$record_dir"
server_pid=""
policy_pid=""

# Stop a process group we started with setsid. First a polite signal: to the evaluator's
# Python process only (so Xvfb keeps running while Isaac shuts down and writes its records),
# or to the whole group if that process is not found; then SIGTERM and SIGKILL to the group.
stop_group() {
  local pid="$1" name="$2" signal="$3" match="$4" waited=0
  if [[ -z "$pid" ]] || ! kill -0 "$pid" 2>/dev/null; then return 0; fi
  printf 'stopping %s (process group %s)\n' "$name" "$pid"
  if [[ -z "$match" ]] || ! pkill "-$signal" -g "$pid" -f "$match" 2>/dev/null; then
    kill "-$signal" -- "-$pid" 2>/dev/null || true
  fi
  while kill -0 "$pid" 2>/dev/null && (( waited < STOP_GRACE_S )); do sleep 1; waited=$((waited + 1)); done
  kill -TERM -- "-$pid" 2>/dev/null || true
  sleep 2
  kill -KILL -- "-$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
}
cleanup() {
  trap '' INT TERM  # a second Ctrl+C must not abort the cleanup half-way
  # The policy runs as a background job, which ignores SIGINT: stop it with SIGTERM.
  stop_group "$policy_pid" policy TERM ""
  stop_group "$server_pid" server INT "env_server"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

fail() {
  printf 'FAIL: %s\n' "$1"
  [[ -f "$2" ]] && { printf -- '--- last lines of %s ---\n' "$2"; tail -n 40 "$2"; }
  exit 1
}

finished() { find "$record_dir" -path '*/episode_*/score.json' | wc -l; }

# gRPC binds with SO_REUSEPORT, so a leftover server would silently share the port and the
# policy could talk to it instead of the new one. Refuse instead.
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
  fail "port $PORT is already in use (a server from an earlier run?). Stop it: pkill -f env_server" ""
fi

server_args=(--device "$DEVICE" --port "$PORT" --record-dir "$record_dir")
[[ -z "$EPISODE_MINUTES" ]] || server_args+=(--episode-minutes "$EPISODE_MINUTES")
printf 'Starting server (device %s, port %s); log: %s/server.log\n' "$DEVICE" "$PORT" "$record_dir"
setsid bash "$RUN_SERVER" "${server_args[@]}" >"$record_dir/server.log" 2>&1 &
server_pid=$!

start=$SECONDS
until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
  kill -0 "$server_pid" 2>/dev/null || fail "server exited before opening port $PORT" "$record_dir/server.log"
  (( SECONDS - start < SERVER_START_TIMEOUT_S )) || fail "server did not open port $PORT within ${SERVER_START_TIMEOUT_S}s" "$record_dir/server.log"
  sleep "$POLL_S"
done
printf 'Server listening after %ss. Starting policy; log: %s/policy.log\n' "$((SECONDS - start))" "$record_dir"
ECM27_EVAL_ENDPOINT="127.0.0.1:$PORT" setsid bash -c "$policy_cmd" >"$record_dir/policy.log" 2>&1 &
policy_pid=$!

last_report=$SECONDS
while (( $(finished) < n )); do
  kill -0 "$server_pid" 2>/dev/null || fail "server exited during the batch" "$record_dir/server.log"
  kill -0 "$policy_pid" 2>/dev/null || fail "policy exited during the batch" "$record_dir/policy.log"
  if (( SECONDS - last_report >= 60 )); then
    printf '%s  %s/%s episodes finished\n' "$(date -u +%H:%M:%S)" "$(finished)" "$n"
    last_report=$SECONDS
  fi
  sleep "$POLL_S"
done

printf '%s/%s episodes finished.\n' "$(finished)" "$n"
cleanup
policy_pid=""
server_pid=""
printf '\nRECORDS: %s\n' "$record_dir"
python3 - "$record_dir" <<'PY'
import json, sys
from pathlib import Path
for score in sorted(Path(sys.argv[1]).glob("**/episode_*/score.json")):
    s = json.loads(score.read_text())
    note = "  (interrupted at stop; ignore)" if s.get("end_reason") == "service_shutdown" else ""
    print(f"  {score.parent}  end_reason={s.get('end_reason')} process_score={s.get('process_score')}{note}")
PY
