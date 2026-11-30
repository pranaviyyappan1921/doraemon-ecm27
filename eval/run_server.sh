#!/usr/bin/env bash
# Start the official ECM 2027 evaluator headless (gRPC server for the policy client).
#
#   OMNI_KIT_ACCEPT_EULA=YES bash eval/run_server.sh [--device cpu|cuda:0] [--port 50000]
#        [--record-dir DIR] [--episode-minutes M]
#
# --device          physics device written into the server config (official default: cpu)
# --record-dir      episode records (default: $WORKSPACE/eval_result/<UTC time>_<device>)
# --episode-minutes wall-clock limit per episode (official --eval_wall_timeout_minutes,
#                   default 300); use e.g. 2 for a short sanity episode
# Runs in the foreground until stopped (Ctrl+C). Needs eval/pod_setup.sh to have completed.
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
SIM_DIR="${SIM_DIR:-$WORKSPACE/ecm2027_sim_track}"
CONFIG_DIR="${CONFIG_DIR:-$WORKSPACE/configs}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

device="cpu"
port="50000"
record_dir=""
episode_minutes=""

usage() { sed -n '2,12p' "$0"; }
need_value() { [[ $# -ge 2 && -n "$2" ]] || { printf 'error: %s needs a value\n' "$1" >&2; exit 1; }; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --device) need_value "$@"; device="$2"; shift 2 ;;
    --port) need_value "$@"; port="$2"; shift 2 ;;
    --record-dir) need_value "$@"; record_dir="$2"; shift 2 ;;
    --episode-minutes) need_value "$@"; episode_minutes="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) printf 'error: unknown option %s\n' "$1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ]]; then
  printf 'error: set OMNI_KIT_ACCEPT_EULA=YES after reading the Isaac Sim EULA (see eval/README.md)\n' >&2
  exit 1
fi
export OMNI_KIT_ACCEPT_EULA
PYTHON="$SIM_DIR/.venv/bin/python"
[[ -x "$PYTHON" ]] || { printf 'error: %s missing; run eval/pod_setup.sh first\n' "$PYTHON" >&2; exit 1; }

config="$CONFIG_DIR/chamber_server_${device//:/}.json"
"$PYTHON" "$REPO_DIR/eval/make_server_config.py" --sim-dir "$SIM_DIR" --device "$device" --out "$config" >/dev/null
[[ -n "$record_dir" ]] || record_dir="$WORKSPACE/eval_result/$(date -u +%Y%m%dT%H%M%SZ)_${device//:/}"
mkdir -p "$record_dir"

args=(
  --remote_protocol=grpc
  --eval_env_config "$config"
  --ipc_host=0.0.0.0 --ipc_port="$port"
  --eval_record_dir "$record_dir"
  --eval_metrics_path "$record_dir/chamber_service_metrics.json"
)
[[ -z "$episode_minutes" ]] || args+=(--eval_wall_timeout_minutes "$episode_minutes")

printf 'CONFIG=%s\nRECORD_DIR=%s\nDEVICE=%s PORT=%s EPISODE_MINUTES=%s\n' \
  "$config" "$record_dir" "$device" "$port" "${episode_minutes:-300 (official default)}"
cd "$SIM_DIR"
# 24-bit virtual screen: xvfb-run's default 8-bit depth can break GL/Vulkan presentation.
exec xvfb-run -a -s "-screen 0 1280x1024x24" bash scripts/run_eval_env.sh "${args[@]}"
