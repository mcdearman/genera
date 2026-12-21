#!/bin/bash
# The Jarvis Labs side of tools/jarvis.sh: runs on the GPU instance, needs no
# SSH from the machine driving it.
#
#   jarvis-agent.sh <branch> <token> [port]
#
# The instance's startup script (tools/jarvis.sh `bootstrap`) clones this
# repository from GitHub and starts this. It then:
#
# 1. installs Rust, Meadow, MeadowTorch and its shim, and Idyll and IdyllTorch
#    and its shim, under /home (once; /home survives a pause),
# 2. serves /home/www read-only on `port`, under /<token>/: the logs, every
#    run's metrics, samples and checkpoints, and status.json,
# 3. every minute pulls `branch` and runs the jobs in jarvis/jobs.txt that have
#    not run yet, one at a time, in file order.
#
# jobs.txt: one job per line, `<id> <command...>`, where the command is
#   collect <config> | train <config> | sample <args...>   (meadow run . -- ...)
#   idyll <command> <args...>                              (idyll run . -- ...: the
#                                                           commands ported to Idyll,
#                                                           docs/idyll-port.md)
#   sh <shell command>                                     (in /home/genera)
#   stop <id>                                              (kill a running job)
#   now <shell command>     (runs at once, beside the running job: for looking
#                            around while a long job runs)
# Blank lines and lines starting with # are skipped. A job's id is never reused:
# its exit code is kept in /home/jobs/<id>.exit and its output in
# /home/logs/<id>.log.
set -u
branch=${1:?branch}
token=${2:?token}
port=${3:-6006}

export CARGO_HOME=/home/.cargo RUSTUP_HOME=/home/.rustup MEADOW_HOME=/home/.meadow IDYLL_HOME=/home/.idyll
export PATH=/home/.cargo/bin:/home/.meadow/bin:/home/.idyll/bin:$PATH
export MEADOW_THREADS=1 MEADOW_TORCH_LIB=/home/.local/lib/libmeadow_torch.so
export IDYLL_TORCH_LIB=/home/.local/lib/libidyll_torch.so
mkdir -p /home/logs /home/jobs /home/www
note() { echo "$(date -u +%FT%TZ) $*"; }

setup() {
  note "setup: start"
  command -v tmux >/dev/null && command -v convert >/dev/null ||
    (apt-get update -qq && apt-get install -y -qq tmux rsync imagemagick curl git >/dev/null)
  [ -x /home/.cargo/bin/cargo ] || curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path >/dev/null
  # Meadow follows its master branch too: MeadowTorch's main may need a newer
  # Meadow than the one built here, so it is rebuilt when master has moved.
  [ -d /home/meadow ] || git clone -q https://github.com/meadow-lang/meadow /home/meadow
  (cd /home/meadow && git checkout -q -- . && git pull -q) || note "setup: meadow pull failed"
  mbuilt=$(cat /home/.meadow/meadow.rev 2>/dev/null)
  mhead=$(git -C /home/meadow rev-parse HEAD)
  if ! command -v meadow >/dev/null || [ "$mbuilt" != "$mhead" ]; then
    (cd /home/meadow && scripts/install.sh --no-modify-path) > /home/logs/setup-meadow.log 2>&1 ||
      { note "setup: meadow failed"; tail -20 /home/logs/setup-meadow.log; return 1; }
    mkdir -p /home/.meadow && echo "$mhead" > /home/.meadow/meadow.rev
    note "setup: Meadow built at $(git -C /home/meadow log --oneline -1)"
  fi
  # MeadowTorch follows its main branch: pulled at every start, and the shim
  # rebuilt when the checkout moved (or was never built).
  # (MeadowTorch is archived at mcdearman/MeadowTorch; meadow-lang/MeadowTorch
  # is now another repository.)
  [ -d /home/MeadowTorch ] || git clone -q https://github.com/mcdearman/MeadowTorch /home/MeadowTorch
  (cd /home/MeadowTorch && git checkout -q -- . && git pull -q) || note "setup: MeadowTorch pull failed"
  built=$(cat /home/.local/lib/meadow_torch.rev 2>/dev/null)
  head=$(git -C /home/MeadowTorch rev-parse HEAD)
  if [ ! -f /home/.local/lib/libmeadow_torch.so ] || [ "$built" != "$head" ]; then
    LIBTORCH=$(python -c 'import os, torch; print(os.path.dirname(torch.__file__))')
    export LIBTORCH
    (cd /home/MeadowTorch && PREFIX=/home/.local shim/build.sh install) > /home/logs/setup-shim.log 2>&1 ||
      { note "setup: shim failed"; tail -20 /home/logs/setup-shim.log; return 1; }
    echo "$head" > /home/.local/lib/meadow_torch.rev
    note "setup: MeadowTorch shim built at $(git -C /home/MeadowTorch log --oneline -1)"
  fi
  # Idyll follows its master branch, built from source as its install script
  # builds it (the Rust driver), and rebuilt when master has moved.
  [ -d /home/idyll ] || git clone -q https://github.com/idyll-org/Idyll /home/idyll
  (cd /home/idyll && git checkout -q -- . && git pull -q) || note "setup: idyll pull failed"
  ibuilt=$(cat /home/.idyll/idyll.rev 2>/dev/null)
  ihead=$(git -C /home/idyll rev-parse HEAD)
  if ! command -v idyll >/dev/null || [ "$ibuilt" != "$ihead" ]; then
    (cd /home/idyll && scripts/install.sh --no-modify-path) > /home/logs/setup-idyll.log 2>&1 ||
      { note "setup: idyll failed"; tail -20 /home/logs/setup-idyll.log; return 1; }
    mkdir -p /home/.idyll && echo "$ihead" > /home/.idyll/idyll.rev
    note "setup: Idyll built at $(git -C /home/idyll log --oneline -1)"
  fi
  # IdyllTorch follows its main branch, as MeadowTorch does.
  [ -d /home/IdyllTorch ] || git clone -q https://github.com/mcdearman/IdyllTorch /home/IdyllTorch
  (cd /home/IdyllTorch && git checkout -q -- . && git pull -q) || note "setup: IdyllTorch pull failed"
  tbuilt=$(cat /home/.local/lib/idyll_torch.rev 2>/dev/null)
  thead=$(git -C /home/IdyllTorch rev-parse HEAD)
  if [ ! -f /home/.local/lib/libidyll_torch.so ] || [ "$tbuilt" != "$thead" ]; then
    LIBTORCH=$(python -c 'import os, torch; print(os.path.dirname(torch.__file__))')
    export LIBTORCH
    (cd /home/IdyllTorch && PREFIX=/home/.local shim/build.sh install) > /home/logs/setup-idyll-shim.log 2>&1 ||
      { note "setup: IdyllTorch shim failed"; tail -20 /home/logs/setup-idyll-shim.log; return 1; }
    echo "$thead" > /home/.local/lib/idyll_torch.rev
    note "setup: IdyllTorch shim built at $(git -C /home/IdyllTorch log --oneline -1)"
  fi
  # Genera's Meadow.toml finds MeadowTorch beside it, and its Idyll.toml
  # IdyllTorch.
  [ -e /home/MeadowTorch ] && [ -e /home/IdyllTorch ] || return 1
  note "setup: done ($(meadow --version 2>&1 | head -1); $(idyll --version 2>&1 | head -1))"
}

serve() {
  ln -sfn /home/logs /home/www/logs
  ln -sfn /home/genera/runs /home/www/runs
  ln -sfn /home/jobs /home/www/jobs
  pgrep -f jarvis_serve.py >/dev/null ||
    (setsid nohup python3 /home/genera/tools/jarvis_serve.py /home/www "$token" "$port" > /home/logs/serve.log 2>&1 < /dev/null &)
}

status() {
  {
    echo "{"
    echo "\"time\": \"$(date -u +%FT%TZ)\","
    echo "\"head\": \"$(git -C /home/genera log --oneline -1 | sed 's/"/\\"/g')\","
    echo "\"running\": \"$(cat /home/jobs/running 2>/dev/null)\","
    echo "\"gpu\": \"$(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null | tr '\n' ' ')\","
    latest=$(ls -td /home/genera/data/*/tmp-* 2>/dev/null | head -1)
    [ -n "$latest" ] && echo "\"collecting\": \"$latest: $(ls "$latest" | grep -c '\.jpg$') jpg, $(ls "$latest" | grep -c '\.rgb$') rgb\","
    echo "\"disk\": \"$(df -h /home | tail -1 | awk '{print $3 " used of " $2}')\","
    echo "\"done\": {"
    first=1
    for f in /home/jobs/*.exit; do
      [ -f "$f" ] || continue
      [ $first = 1 ] || echo ","
      first=0
      printf '"%s": %s' "$(basename "$f" .exit)" "$(cat "$f")"
    done
    echo "}}"
  } > /home/www/status.json.tmp && mv /home/www/status.json.tmp /home/www/status.json
}

pull() {
  cd /home/genera && git fetch -q origin "$branch" && git reset -q --hard FETCH_HEAD
}

# Write a job's command to a script and start it in tmux session `session`,
# its output in /home/logs/<id>.log; `finish` is run after it (or nothing).
launch() {
  local id=$1 session=$2 command=$3 finish=$4
  printf '%s\n' "$command" > "/home/jobs/$id.cmd"
  printf 'cd /home/genera\n%s\n' "$command" > "/home/jobs/$id.sh"
  tmux new-session -d -s "$session" "bash /home/jobs/$id.sh > /home/logs/$id.log 2>&1; $finish"
}

# First every `stop` and `now` line not yet handled, wherever it stands; then
# the next ordinary job, if none is running.
tick() {
  local running id cmd rest
  [ -f /home/genera/jarvis/jobs.txt ] || return 0
  while read -r id cmd rest; do
    case "$id" in ''|'#'*) continue ;; esac
    [ -f "/home/jobs/$id.exit" ] && continue
    case "$cmd" in
      stop)
        tmux kill-session -t "job-$rest" 2>/dev/null && note "stopped $rest"
        echo 143 > "/home/jobs/$rest.exit"
        echo 0 > "/home/jobs/$id.exit"
        ;;
      now)
        note "now $id: $rest"
        echo 0 > "/home/jobs/$id.exit"
        launch "$id" "now-$id" "$rest" "true"
        ;;
    esac
  done < /home/genera/jarvis/jobs.txt
  running=$(cat /home/jobs/running 2>/dev/null)
  if [ -n "$running" ] && ! tmux has-session -t "job-$running" 2>/dev/null; then
    rm -f /home/jobs/running
    running=""
  fi
  [ -n "$running" ] && return 0
  while read -r id cmd rest; do
    case "$id" in ''|'#'*) continue ;; esac
    [ -f "/home/jobs/$id.exit" ] && continue
    case "$cmd" in stop|now) continue ;; esac
    local line
    case "$cmd" in
      sh) line="$rest" ;;
      idyll) line="idyll run . -- $rest" ;;
      *) line="meadow run . -- $cmd $rest" ;;
    esac
    note "start $id: $line"
    echo "$id" > /home/jobs/running
    launch "$id" "job-$id" "$line" "echo \$? > /home/jobs/$id.exit"
    return 0
  done < /home/genera/jarvis/jobs.txt
}

pull
mkdir -p /home/genera/runs
serve
until setup; do note "setup: retrying in 5 minutes"; sleep 300; done
self=$(sha1sum "$0" | cut -d' ' -f1)
while true; do
  pull || note "pull failed"
  # A new version of this script takes over at once; jobs run on in tmux.
  if [ "$(sha1sum "$0" | cut -d' ' -f1)" != "$self" ]; then
    note "agent changed: restarting"
    exec bash "$0" "$branch" "$token" "$port"
  fi
  serve
  tick
  status
  sleep 60
done
