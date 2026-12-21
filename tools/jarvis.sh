#!/bin/sh
# Train on a Jarvis Labs GPU instance, with no SSH: the instance drives itself.
#
#   tools/jarvis.sh up [GPU] [STORAGE_GB]   create the instance (default RTX-PRO6000, 300 GB)
#   tools/jarvis.sh status                  the instance's status.json: running job, finished ones, GPU
#   tools/jarvis.sh logs <job> [lines]      the end of a job's log (or `agent`, `setup-idyll`, ...)
#   tools/jarvis.sh get <path> [out]        fetch a file the instance serves (e.g. runs/x/metrics.jsonl)
#   tools/jarvis.sh pull <run name>         copy runs/<run>/ back: metrics, config, samples (not checkpoints)
#   tools/jarvis.sh url                     the instance's file server
#   tools/jarvis.sh api                     the address Genera's app is given (docs/app.md)
#   tools/jarvis.sh pause | resume | destroy
#
# How it works: `up` uploads a startup script to Jarvis Labs that clones this
# repository from GitHub at the current branch and starts
# tools/jarvis-agent.sh. The agent installs Idyll (and the Meadow runtime it
# runs on) and IdyllTorch, pulls the branch every minute, and runs the jobs listed in
# jarvis/jobs.txt that have not run yet. So to run something, add a line to
# jarvis/jobs.txt, commit and push the branch:
#
#   collect-1 collect configs/collect-openimages.json
#   train-1 train configs/dit-s-64.json
#
# The agent serves its logs and runs over the instance's HTTPS endpoint, under
# a random token kept in .jarvis/token; `status`, `logs`, `get` and `pull` read
# from there. Needs the Jarvis Labs API key in JL_API_KEY or JARVIS_API_KEY,
# Python 3.10+ (the `jl` CLI goes into .jarvis/venv on first use) and curl.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
state="$root/.jarvis"
mkdir -p "$state"
port=6006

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

# The HTTPS endpoint Jarvis Labs gives the agent's port, with the token.
url() {
  if [ ! -s "$state/url" ]; then
    jl get "$(instance)" --json | python3 -c '
import json, sys
d = json.load(sys.stdin)
d = d.get("instance", d)
for e in d.get("endpoints") or []:
    print(e.rstrip("/"))
' > "$state/endpoints"
    # Which endpoint is the agent's port is not documented: take the one that
    # answers under the token.
    for e in $(cat "$state/endpoints"); do
      if curl -fsS -o /dev/null "$e/$(cat "$state/token")/logs/" 2>/dev/null; then echo "$e" > "$state/url"; break; fi
    done
  fi
  [ -s "$state/url" ] || { rm -f "$state/url"; echo "the instance has no HTTP endpoint yet" >&2; exit 1; }
  echo "$(cat "$state/url")/$(cat "$state/token")"
}

fetch() { curl -fsSL --retry 3 "$(url)/$1"; }

# Fill in tools/jarvis-bootstrap.sh for this branch and upload it as the
# account's startup script `genera-<branch>`, replacing an older one; prints
# its id.
upload_script() {
  branch=$(git -C "$root" branch --show-current)
  [ -s "$state/token" ] || python3 -c 'import secrets; print(secrets.token_urlsafe(24))' > "$state/token"
  sed -e "s|@BRANCH@|$branch|" -e "s|@TOKEN@|$(cat "$state/token")|" -e "s|@PORT@|$port|" \
    "$root/tools/jarvis-bootstrap.sh" > "$state/bootstrap.sh"
  script_ids() {
    jl scripts list --json | python3 -c '
import json, sys
print(" ".join(str(s["script_id"]) for s in json.load(sys.stdin) if s.get("script_name") == sys.argv[1]))
' "genera-$branch"
  }
  for old in $(script_ids); do jl scripts remove "$old" --yes >/dev/null 2>&1 || jl scripts remove "$old" >/dev/null; done
  jl scripts add "$state/bootstrap.sh" --name "genera-$branch" --json > "$state/script.json"
  script_id=$(jl scripts list --json | python3 -c '
import json, sys
d = json.load(sys.stdin)
items = d if isinstance(d, list) else d.get("scripts", d.get("script_meta", []))
name = sys.argv[1]
ids = [s.get("script_id", s.get("id")) for s in items if s.get("script_name", s.get("name")) == name]
print(ids[-1] if ids else "")
' "genera-$branch")
  [ -n "$script_id" ] || { echo "could not find the uploaded startup script" >&2; exit 1; }
  echo "$script_id"
}

action=${1:-}
[ $# -gt 0 ] && shift

case "$action" in
  up)
    gpu=${1:-RTX-PRO6000}
    storage=${2:-300}
    branch=$(git -C "$root" branch --show-current)
    script_id=$(upload_script)
    jl create --gpu "$gpu" --storage "$storage" --name genera \
      --script-id "$script_id" --yes --json > "$state/created.json"
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("machine_id") or d["instance"]["machine_id"])' "$state/created.json" > "$state/instance"
    rm -f "$state/url"
    echo "instance $(instance) on $gpu, branch $branch: $(url)"
    ;;
  status) fetch status.json; echo ;;
  logs) fetch "logs/${1:?usage: tools/jarvis.sh logs <job>}.log" | tail -n "${2:-40}" ;;
  get)
    if [ $# -gt 1 ]; then fetch "$1" > "$2"; else fetch "$1"; fi
    ;;
  pull)
    run=${1:?"usage: tools/jarvis.sh pull <run name>"}
    mkdir -p "$root/runs/$run/samples"
    for f in config.json metrics.jsonl; do fetch "runs/$run/$f" > "$root/runs/$run/$f" || true; done
    fetch "runs/$run/samples/" | grep -oE 'href="[^"]+\.png"' | cut -d'"' -f2 | while read -r png; do
      [ -f "$root/runs/$run/samples/$png" ] || fetch "runs/$run/samples/$png" > "$root/runs/$run/samples/$png"
    done
    ls "$root/runs/$run/samples" | tail -3
    tail -n 2 "$root/runs/$run/metrics.jsonl"
    ;;
  url) url ;;
  api)
    # Genera's server (`serve`, started by a job) behind the file server.
    echo "$(url)/api"
    ;;
  restart)
    # Upload the startup script again and pause and resume the instance, which
    # runs it: for changes to the bootstrap itself (the agent pulls the rest).
    script_id=$(upload_script)
    jl pause "$(instance)" --yes
    jl resume "$(instance)" --script-id "$script_id" --yes --json > "$state/resumed.json"
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); d=d.get("instance", d); print(d.get("machine_id", ""))' "$state/resumed.json" > "$state/instance.new" || true
    [ -s "$state/instance.new" ] && mv "$state/instance.new" "$state/instance"
    rm -f "$state/url"
    echo "instance $(instance) restarted"
    ;;
  pause|destroy)
    jl "$action" "$(instance)" --yes
    rm -f "$state/url"
    [ "$action" = destroy ] && rm -f "$state/instance"
    ;;
  resume)
    jl resume "$(instance)" --yes --json > "$state/resumed.json"
    python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d.get("machine_id") or d.get("instance", {}).get("machine_id", ""))' "$state/resumed.json" > "$state/instance.new" || true
    [ -s "$state/instance.new" ] && mv "$state/instance.new" "$state/instance"
    rm -f "$state/url"
    url
    ;;
  *)
    sed -n '2,29p' "$0"
    exit 1
    ;;
esac
