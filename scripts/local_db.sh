#!/usr/bin/env bash
# Throwaway Postgres for development on Linux with postgresql-16 and pgvector installed.
# Listens only on a private Unix socket. Prints the DSN to export as ATLAS_DSN.
set -euo pipefail
dir="${1:-/tmp/atlas-pg}"
bin=/usr/lib/postgresql/16/bin
run() { if [ "$(id -u)" = 0 ]; then runuser -u postgres -- "$@"; else "$@"; fi; }
mkdir -p "$dir"
if [ "$(id -u)" = 0 ]; then chown postgres "$dir"; fi
[ -d "$dir/db" ] || run "$bin/initdb" -D "$dir/db" -U postgres --auth=trust --encoding=UTF8 --locale=C.UTF-8 >/dev/null
run "$bin/pg_ctl" -D "$dir/db" status >/dev/null ||
  run "$bin/pg_ctl" -D "$dir/db" -l "$dir/log" -o "-c listen_addresses='' -k $dir" -w start >/dev/null
echo "host=$dir user=postgres dbname=postgres"
