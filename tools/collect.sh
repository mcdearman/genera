#!/bin/sh
# Collect a dataset in fresh processes of a few shards each, until done:
#   tools/collect.sh <config>
# (The collector slows to a crawl when one process builds many shards; each
# run stops after the config's `shards_per_run` and the next resumes.)
set -u
config=${1:?usage: tools/collect.sh <config>}
for run in $(seq 1 500); do
  out=$(meadow run . -- collect "$config" 2>&1) || { printf '%s\n' "$out"; exit 1; }
  printf '%s\n' "$out" | grep '^collect: '
  printf '%s\n' "$out" | grep -q '^collect: done' && exit 0
done
echo "collect.sh: not done after 500 runs" >&2
exit 1
