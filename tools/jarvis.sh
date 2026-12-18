#!/bin/sh
# Train on a Jarvis Labs GPU instance, driven from this machine.
#
#   tools/jarvis.sh up [GPU] [STORAGE_GB]   create the instance (default A100, 300 GB), register an SSH key
#   tools/jarvis.sh setup                   install Rust, Meadow, MeadowTorch and its shim on it
#   tools/jarvis.sh push                    send this checkout's HEAD to it
#   tools/jarvis.sh collect <config>        build the dataset there, in tmux session `collect`
#   tools/jarvis.sh train <config>          train there, in a tmux session named after the config
#   tools/jarvis.sh status                  sessions running, their last lines, the GPU
#   tools/jarvis.sh logs <session>          follow a session's log
#   tools/jarvis.sh pull <run name>         copy runs/<run name>/ back (checkpoint, samples, metrics)
#   tools/jarvis.sh ssh                     a shell on the instance
#   tools/jarvis.sh pause | resume | destroy
#
# A typical first run:
#
#   tools/jarvis.sh up && tools/jarvis.sh setup && tools/jarvis.sh push
#   tools/jarvis.sh collect configs/collect-openimages.json   # about an hour
#   tools/jarvis.sh train configs/dit-s-64.json
#   tools/jarvis.sh pull dit-s-64
#   tools/jarvis.sh pause                                     # stop paying for the GPU
#
# Needs the Jarvis Labs API key in JL_API_KEY or JARVIS_API_KEY, Python 3.10+
# (for the `jl` CLI, installed into .jarvis/venv on first use), ssh and rsync.
# The instance id is kept in .jarvis/instance. Everything on the instance lives
# under /home, the part of a Jarvis Labs container that survives a pause.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
state="$root/.jarvis"
mkdir -p "$state"

: "${JL_API_KEY:=${JARVIS_API_KEY:-}}"
export JL_API_KEY
[ -n "$JL_API_KEY" ] || { echo "set JL_API_KEY or JARVIS_API_KEY to your Jarvis Labs API key" >&2; exit 1; }

jl() {
  if [ ! -x "$state/venv/bin/jl" ]; then
    python3 -m venv "$state/venv" >&2
    "$state/venv/bin/pip" install -q jarvislabs >&2
  fi
  "$state/venv/bin/jl" "$@"
}

instance() {
  [ -f "$state/instance" ] || { echo "no instance yet: run tools/jarvis.sh up" >&2; exit 1; }
  cat "$state/instance"
}

# The instance's SSH command, as Jarvis Labs gives it (`ssh -p PORT root@HOST`).
ssh_command() {
  jl ssh "$(instance)" --print-command
}

remote() {
  # shellcheck disable=SC2046
  $(ssh_command) -o BatchMode=yes -o LogLevel=ERROR -o StrictHostKeyChecking=accept-new "$@"
}

# `-e` for rsync: the SSH command without the destination.
rsync_ssh() {
  ssh_command | awk '{ for (i = 1; i < NF; i++) printf "%s ", $i; print "-o BatchMode=yes -o LogLevel=ERROR -o StrictHostKeyChecking=accept-new" }'
}

destination() { ssh_command | awk '{ print $NF }'; }

action=${1:-}
[ $# -gt 0 ] && shift

case "$action" in
  up)
    gpu=${1:-A100}
    storage=${2:-300}
    key="$HOME/.ssh/id_ed25519"
    [ -f "$key" ] || ssh-keygen -q -t ed25519 -N "" -f "$key"
    if ! jl ssh-key list --json 2>/dev/null | grep -q "$(cut -d' ' -f2 "$key.pub")"; then
      jl ssh-key add "$key.pub" --name "genera-$(hostname)"
    fi
    jl create --gpu "$gpu" --storage "$storage" --name genera --yes --json > "$state/created.json"
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["machine_id"])' "$state/created.json" > "$state/instance"
    echo "instance $(instance) is running: $(ssh_command)"
    ;;
  setup)
    remote 'bash -s' <<'REMOTE'
set -eu
export CARGO_HOME=/home/.cargo RUSTUP_HOME=/home/.rustup MEADOW_HOME=/home/.meadow
command -v tmux >/dev/null || (apt-get update -qq && apt-get install -y -qq tmux rsync imagemagick >/dev/null)
command -v convert >/dev/null || (apt-get update -qq && apt-get install -y -qq imagemagick >/dev/null)
[ -x /home/.cargo/bin/cargo ] || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path >/dev/null
export PATH=/home/.cargo/bin:/home/.meadow/bin:$PATH
[ -d /home/meadow ] || git clone -q https://github.com/meadow-lang/meadow /home/meadow
(cd /home/meadow && git pull -q && scripts/install.sh --no-modify-path) > /home/setup-meadow.log 2>&1 || { tail -20 /home/setup-meadow.log; exit 1; }
[ -d /home/MeadowTorch ] || git clone -q https://github.com/meadow-lang/MeadowTorch /home/MeadowTorch
cd /home/MeadowTorch && git pull -q
# Meadow dropped its float operators (`+.`, `<.`, ...); until MeadowTorch's
# own fix is merged, apply it here. Idempotent.
sed -i -E 's/ (\+|-|\*|\/|<|>)\. / \1 /g' src/Lib.mw
export LIBTORCH=$(python -c 'import os, torch; print(os.path.dirname(torch.__file__))')
PREFIX=/home/.local shim/build.sh test 2>&1 | tail -1
PREFIX=/home/.local shim/build.sh install 2>&1 | tail -1
mkdir -p /home/git /home/logs
[ -d /home/git/genera.git ] || git init -q --bare /home/git/genera.git
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
meadow --version
REMOTE
    ;;
  push)
    branch=$(git -C "$root" branch --show-current)
    GIT_SSH_COMMAND="$(rsync_ssh)" git -C "$root" push -q -f "$(destination):/home/git/genera.git" "$branch"
    remote "[ -d /home/genera ] || git clone -q /home/git/genera.git -b $branch /home/genera; cd /home/genera && git fetch -q origin && git checkout -q $branch && git reset -q --hard origin/$branch && git log --oneline -1"
    ;;
  collect|train)
    config=${1:?"usage: tools/jarvis.sh $action <config>"}
    session=$action
    [ "$action" = train ] && session=$(basename "$config" .json)
    env='export PATH=/home/.cargo/bin:/home/.meadow/bin:$PATH MEADOW_HOME=/home/.meadow MEADOW_THREADS=1 MEADOW_TORCH_LIB=/home/.local/lib/libmeadow_torch.so'
    remote "tmux new-session -d -s $session '$env; cd /home/genera && meadow run . -- $action $config > /home/logs/$session.log 2>&1; echo EXIT \$? >> /home/logs/$session.log' && echo started $session"
    ;;
  status)
    remote 'tmux ls 2>/dev/null | cut -d: -f1 | tr "\n" " "; echo; for log in /home/logs/*.log; do [ -f "$log" ] && echo "$(basename $log .log): $(tail -1 $log | cut -c1-160)"; done; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader'
    ;;
  logs)
    remote "tail -n 40 -f /home/logs/${1:?usage: tools/jarvis.sh logs <session>}.log"
    ;;
  pull)
    run=${1:?"usage: tools/jarvis.sh pull <run name>"}
    mkdir -p "$root/runs/$run"
    rsync -a -e "$(rsync_ssh)" "$(destination):/home/genera/runs/$run/" "$root/runs/$run/"
    ls "$root/runs/$run" "$root/runs/$run/samples" | tail -5
    ;;
  ssh)
    # shellcheck disable=SC2046
    exec $(ssh_command)
    ;;
  pause|resume|destroy)
    jl "$action" "$(instance)" --yes
    [ "$action" = destroy ] && rm -f "$state/instance"
    ;;
  *)
    sed -n '2,15p' "$0"
    exit 1
    ;;
esac
