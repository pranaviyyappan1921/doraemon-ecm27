#!/usr/bin/env bash
# Prepare a fresh rented GPU pod (Ubuntu 24.04, NVIDIA RTX, volume at /workspace) for the
# official ECM 2027 evaluator. Safe to re-run. Everything is logged to $WORKSPACE/setup.log.
#
#   bash eval/pod_setup.sh --render-check-only     # step a only: is this host usable?
#   OMNI_KIT_ACCEPT_EULA=YES bash eval/pod_setup.sh  # full setup (after reading the Isaac Sim EULA)
#
# Exit codes: 0 = OK, 2 = render check failed (terminate the pod, rent another host), 1 = other error.
# Settings (environment variables, defaults in brackets): WORKSPACE [/workspace],
# SIM_DIR [$WORKSPACE/ecm2027_sim_track], SIM_REPO_URL [https://github.com/rocochallenge/ecm2027_sim_track.git],
# SIM_REF [main], MIN_SIM_COMMIT [17159e5], MIN_DRIVER_MAJOR [580], REINSTALL [0].
set -euo pipefail

WORKSPACE="${WORKSPACE:-/workspace}"
SIM_DIR="${SIM_DIR:-$WORKSPACE/ecm2027_sim_track}"
SIM_REPO_URL="${SIM_REPO_URL:-https://github.com/rocochallenge/ecm2027_sim_track.git}"
SIM_REF="${SIM_REF:-main}"
MIN_SIM_COMMIT="${MIN_SIM_COMMIT:-17159e5}"
MIN_DRIVER_MAJOR="${MIN_DRIVER_MAJOR:-580}"
CONFIG_DIR="${CONFIG_DIR:-$WORKSPACE/configs}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="$WORKSPACE/setup.log"
# Keep pip's download cache on the persistent volume, so a re-run after a pod restart is fast.
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$WORKSPACE/.cache/pip}"
# Never wait for a password over SSH: a private/wrong repo URL must fail, not hang.
export GIT_TERMINAL_PROMPT=0

APT_PACKAGES=(
  # official README "Evaluator: install and run the simulator"
  git git-lfs build-essential cmake pkg-config
  libgl1 libegl1 libglx0 libglib2.0-0 libsm6 libice6 libxrender1
  libxext6 libxrandr2 libxi6 libxcursor1 libxinerama1 libxkbcommon0
  libvulkan1 vulkan-tools ffmpeg xvfb
  # additions: Python 3.12 venv support on Ubuntu 24.04, tmux for SSH sessions
  python3.12 python3.12-venv tmux ca-certificates
)

if [[ "$(id -u)" -eq 0 ]]; then SUDO=(); else SUDO=(sudo -n); fi  # -n: fail instead of prompting
APT_UPDATED=0

step() { printf '\n==== %s ====\n' "$*"; }

apt_install() {
  if [[ "$APT_UPDATED" -eq 0 ]]; then
    "${SUDO[@]}" apt-get update
    APT_UPDATED=1
  fi
  "${SUDO[@]}" env DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends "$@"
}

render_fail() {
  printf 'FAIL (render check): %s\n' "$*"
  printf '=> This host cannot run Isaac Sim rendering. Terminate the pod and rent another host.\n'
  exit 2
}

render_check() {
  step "a. Render check"
  command -v nvidia-smi >/dev/null 2>&1 || render_fail "nvidia-smi not found: no NVIDIA driver on this host"
  local driver major summary
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  major="${driver%%.*}"
  [[ "$major" =~ ^[0-9]+$ ]] || render_fail "could not read the driver version from nvidia-smi (got '${driver}')"
  if (( major < MIN_DRIVER_MAJOR )); then
    render_fail "NVIDIA driver ${driver} is too old (need ${MIN_DRIVER_MAJOR} or newer)"
  fi
  printf 'OK NVIDIA driver %s (>= %s)\n' "$driver" "$MIN_DRIVER_MAJOR"
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true

  apt_install vulkan-tools
  if ! summary="$(vulkaninfo --summary 2>&1)"; then
    printf '%s\n' "$summary" | tail -n 20
    render_fail "vulkaninfo --summary failed: no working Vulkan driver. The container must expose NVIDIA graphics (NVIDIA_DRIVER_CAPABILITIES=all, /usr/share/vulkan/icd.d/nvidia_icd.json)."
  fi
  printf '%s\n' "$summary" | grep -E 'deviceName|driverName|apiVersion' || true
  if ! grep -Eq '(deviceName|driverName)[[:space:]]*=[[:space:]]*NVIDIA' <<<"$summary"; then
    render_fail "vulkaninfo lists no NVIDIA device (only software rendering such as llvmpipe)"
  fi
  printf 'RENDER CHECK PASSED\n'
}

require_eula() {
  if [[ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ]]; then
    printf 'STOP: Isaac Sim requires accepting the NVIDIA Isaac Sim EULA. A person must read it and decide.\n'
    printf '      Then re-run:  OMNI_KIT_ACCEPT_EULA=YES bash %s\n' "$0"
    exit 1
  fi
  export OMNI_KIT_ACCEPT_EULA
}

install_packages() {
  step "b. System packages"
  apt_install "${APT_PACKAGES[@]}"
  git lfs install --skip-repo
  df -h "$WORKSPACE" | tail -n 1
}

update_sim_repo() {
  step "c. Official repo ($SIM_REPO_URL, $SIM_REF)"
  if [[ -d "$SIM_DIR/.git" ]]; then
    git -C "$SIM_DIR" fetch --tags origin
  else
    git clone "$SIM_REPO_URL" "$SIM_DIR"
  fi
  git -C "$SIM_DIR" checkout "$SIM_REF"
  if git -C "$SIM_DIR" symbolic-ref -q HEAD >/dev/null; then
    git -C "$SIM_DIR" pull --ff-only origin "$SIM_REF"
  fi
  git -C "$SIM_DIR" lfs pull
  SIM_COMMIT="$(git -C "$SIM_DIR" rev-parse HEAD)"
  printf 'Official repo at: %s\n' "$(git -C "$SIM_DIR" log -1 --format='%h %cs %s')"
  if ! git -C "$SIM_DIR" merge-base --is-ancestor "$MIN_SIM_COMMIT" "$SIM_COMMIT"; then
    printf 'FAIL: official repo commit %s is older than %s (or unrelated to it).\n' "$SIM_COMMIT" "$MIN_SIM_COMMIT"
    exit 1
  fi
}

install_python_env() {
  step "d. Python 3.12 venv and official installer"
  cd "$SIM_DIR"
  [[ -x .venv/bin/python ]] || python3.12 -m venv .venv
  # shellcheck disable=SC1091  # created above
  source .venv/bin/activate
  local marker=".venv/.doraemon_installed_commit"
  if [[ "${REINSTALL:-0}" != "1" && -f "$marker" && "$(cat "$marker")" == "$SIM_COMMIT" ]]; then
    printf 'install_env.sh already completed for %s (set REINSTALL=1 to force).\n' "$SIM_COMMIT"
  else
    bash scripts/install_env.sh
    python -m pip install -r requirements/policy-grpc.txt
    printf '%s\n' "$SIM_COMMIT" >"$marker"
  fi
  python scripts/check_environment.py
}

write_server_config() {
  step "e. Server config"
  "$SIM_DIR/.venv/bin/python" "$REPO_DIR/eval/make_server_config.py" \
    --sim-dir "$SIM_DIR" --device cpu --out "$CONFIG_DIR/chamber_server_cpu.json"
}

main() {
  printf '%s  pod_setup.sh %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
  render_check
  [[ "${1:-}" == "--render-check-only" ]] && return 0
  require_eula
  install_packages
  update_sim_repo
  install_python_env
  write_server_config
  printf '\nSETUP COMPLETE. Next: bash %s/eval/run_batch.sh 1 example\n' "$REPO_DIR"
}

case "${1:-}" in
  ""|--render-check-only) ;;
  -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
  *) printf 'Unknown option: %s (use --help)\n' "$1" >&2; exit 1 ;;
esac

mkdir -p "$WORKSPACE"
main "$@" 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"
