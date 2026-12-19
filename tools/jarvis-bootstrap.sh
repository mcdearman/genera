#!/bin/bash
# genera's Jarvis Labs startup script: fetch the repository and hand over to
# tools/jarvis-agent.sh. `tools/jarvis.sh up` fills in BRANCH, TOKEN and PORT
# and uploads the result: Jarvis Labs does not document how --script-args
# reach a script, so nothing is passed that way. The uploaded script is
# private to the account.
mkdir -p /home/logs /home/www
exec >> /home/logs/bootstrap.log 2>&1
echo "$(date -u +%FT%TZ) bootstrap as $(id -un) in $(pwd), $# args, PATH=$PATH"
# A startup script may not get a login shell's PATH; the template's Python is
# often under /opt/conda.
for profile in /etc/profile /root/.bashrc; do [ -f "$profile" ] && . "$profile" > /dev/null 2>&1; done
export PATH=/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$PATH
command -v python3 > /dev/null || ln -sf "$(command -v python)" /usr/local/bin/python3
echo "python3: $(command -v python3), python: $(command -v python), git: $(command -v git)"
branch=@BRANCH@
token=@TOKEN@
port=@PORT@
# Serve the logs straight away, so a failure below can be seen.
mkdir -p "/home/www/serve/$token"
ln -sfn /home/logs "/home/www/serve/$token/logs"
(setsid nohup python3 -m http.server "$port" --bind 0.0.0.0 --directory /home/www/serve > /dev/null 2>&1 < /dev/null &)
# The startup script runs before the container's DNS works ("Could not resolve
# host: github.com"), so the rest waits for the network in the background and
# the script itself returns at once.
start() {
  for try in $(seq 1 120); do
    if [ -d /home/genera/.git ]; then
      git -C /home/genera fetch -q origin "$branch" && git -C /home/genera reset -q --hard FETCH_HEAD && break
    else
      rm -rf /home/genera
      git clone -q -b "$branch" https://github.com/mcdearman/genera /home/genera && break
    fi
    echo "$(date -u +%FT%TZ) no network yet (try $try), retrying in 10s"
    sleep 10
  done
  if [ ! -f /home/genera/tools/jarvis-agent.sh ]; then
    echo "$(date -u +%FT%TZ) could not fetch the repository; the log server stays up"
    return 1
  fi
  pkill -f jarvis-agent.sh
  sleep 1
  # The agent serves the same port itself.
  pkill -f "http.server $port"
  setsid nohup bash /home/genera/tools/jarvis-agent.sh "$branch" "$token" "$port" >> /home/logs/agent.log 2>&1 < /dev/null &
  echo "$(date -u +%FT%TZ) agent started"
}
(start &)
echo "$(date -u +%FT%TZ) bootstrap done; fetching the repository in the background"
