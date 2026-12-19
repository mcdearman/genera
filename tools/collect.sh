#!/bin/sh
# Collect a dataset in fresh processes of a few shards each, until done:
#   tools/collect.sh <config>
# (Each run stops after the config's `shards_per_run` and the next resumes.
# One process used to slow to a crawl after a few shards; that is fixed, and
# `meadow run . -- collect <config>` with `shards_per_run` 0 builds them all.)
set -u
config=${1:?usage: tools/collect.sh <config>}
for run in $(seq 1 500); do
  out=$(meadow run . -- collect "$config" 2>&1) || { printf '%s\n' "$out"; exit 1; }
  printf '%s\n' "$out" | grep '^collect: '
  printf '%s\n' "$out" | grep -q '^collect: done' && exit 0
done
echo "collect.sh: not done after 500 runs" >&2
exit 1
