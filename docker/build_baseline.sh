#!/usr/bin/env bash
# Build the policy image (organisers' ACT baseline) from a small staged build context.
#
#   bash docker/build_baseline.sh [--sim-dir DIR] [--checkpoint DIR] [--tag TAG] [--save FILE.tar]
#   bash docker/build_baseline.sh --stage-only DIR   # only assemble the build context (no Docker)
#
# The context holds just what the image needs: the 4 official gRPC client files (as copied by the
# official examples/policy_docker/Dockerfile), our policy/ package, docker/policy_client.py and the
# ACT checkpoint. Never the official repo's .venv/.deps (tens of GB) or any demo data.
# Defaults: --sim-dir $WORKSPACE/ecm2027_sim_track if it exists, else ../ecm2027_sim_track;
# --checkpoint checkpoints/act_baseline/checkpoint-40000/pretrained_model; --tag doraemon-act-baseline:latest.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
sim_dir="${WORKSPACE:-/workspace}/ecm2027_sim_track"
[[ -d "$sim_dir" ]] || sim_dir="$REPO_DIR/../ecm2027_sim_track"
checkpoint="$REPO_DIR/checkpoints/act_baseline/checkpoint-40000/pretrained_model"
tag="doraemon-act-baseline:latest"
save=""
stage_only=""

need_value() { [[ $# -ge 2 && -n "$2" ]] || { printf 'error: %s needs a value\n' "$1" >&2; exit 1; }; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sim-dir) need_value "$@"; sim_dir="$2"; shift 2 ;;
    --checkpoint) need_value "$@"; checkpoint="$2"; shift 2 ;;
    --tag) need_value "$@"; tag="$2"; shift 2 ;;
    --save) need_value "$@"; save="$2"; shift 2 ;;
    --stage-only) need_value "$@"; stage_only="$2"; shift 2 ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) printf 'error: unknown option %s\n' "$1" >&2; exit 1 ;;
  esac
done

official_files=(
  robofinals/__init__.py
  robofinals/distributed/chamber_schema.py
  robofinals/distributed/grpc_policy.py
  robofinals/distributed/policy_v1_pb2.py
)
for f in "${official_files[@]}"; do
  [[ -f "$sim_dir/$f" ]] || { printf 'error: %s not found (set --sim-dir to the official repo)\n' "$sim_dir/$f" >&2; exit 1; }
done
missing=()
for f in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json; do
  [[ -f "$checkpoint/$f" ]] || missing+=("$f")
done
if [[ ${#missing[@]} -gt 0 ]]; then
  printf 'error: checkpoint %s is missing: %s. Download it first (policy/README_act_baseline.md).\n' \
    "$checkpoint" "${missing[*]}" >&2
  exit 1
fi

if [[ -n "$stage_only" ]]; then
  stage="$stage_only"
  if [[ -d "$stage" && -n "$(ls -A "$stage")" ]]; then
    printf 'error: %s is not empty; give a new or empty folder\n' "$stage" >&2
    exit 1
  fi
  mkdir -p "$stage"
else
  stage="$(mktemp -d)"
  trap 'rm -rf "$stage"' EXIT
fi

for f in "${official_files[@]}"; do
  mkdir -p "$stage/$(dirname "$f")"
  cp "$sim_dir/$f" "$stage/$f"
done
mkdir -p "$stage/policy" "$stage/checkpoint"
cp "$REPO_DIR"/policy/*.py "$stage/policy/"
cp "$REPO_DIR/docker/policy_client.py" "$stage/policy_client.py"
cp "$REPO_DIR/docker/Dockerfile.baseline" "$stage/Dockerfile"
find "$checkpoint" -maxdepth 1 -type f -exec cp {} "$stage/checkpoint/" \;

printf 'Build context: %s (%s)\n' "$stage" "$(du -sh "$stage" | cut -f1)"
printf 'Official client files from: %s (commit %s)\n' "$sim_dir" "$(git -C "$sim_dir" rev-parse --short HEAD 2>/dev/null || echo unknown)"
if [[ -n "$stage_only" ]]; then
  printf 'Stage only: not building.\n'
  exit 0
fi

docker build -t "$tag" "$stage"
printf 'Built %s\n' "$tag"
if [[ -n "$save" ]]; then
  docker save -o "$save" "$tag"
  printf 'Saved %s (%s)\n' "$save" "$(du -h "$save" | cut -f1)"
fi
