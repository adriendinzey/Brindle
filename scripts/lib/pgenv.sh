# Shared discovery for the worktree's pgrx-managed Postgres.
#
# Sourced, not executed. Sets: PGRX_HOME, pg_config, bindir, port, host.
# Callers set PG first (the major version) and must have `set -u` tolerated —
# every variable here is assigned before use.
#
# This exists because two drivers need the same three non-obvious facts, and a
# second copy of them drifts: the port is derived from a config key pgrx does
# not expose, a stock config.toml omits that key entirely, and pgrx puts the
# unix socket in PGRX_HOME rather than /tmp.

# An optional third argument is a PGRX_HOME to use instead of the worktree's own.
pgenv_load() {
  local repo_root="$1"
  local major="$2"
  local other_home="${3:-}"

  # The worktree's isolated PGRX_HOME / CARGO_TARGET_DIR, exactly as
  # scripts/pgx.sh loads them, so a task uses its own Postgres and build dir.
  if [[ -f "$repo_root/.cargo/worktree-env" ]]; then
    # shellcheck disable=SC1091
    . "$repo_root/.cargo/worktree-env"
  fi
  # Outside a task worktree PGRX_HOME is unset, and `set -u` would kill the
  # caller with "unbound variable" instead of the clearer errors below.
  : "${PGRX_HOME:=$HOME/.pgrx}"
  # Applied last, because worktree-env above has just pointed PGRX_HOME at the
  # sandbox. A parameter and not a variable read here: the SQL tests load this
  # file too, and must not follow an exported BENCH_PGRX_HOME onto a Postgres
  # that has no assertions.
  PGRX_HOME="${other_home:-$PGRX_HOME}"
  export PGRX_HOME

  pg_config="$(cargo pgrx info pg-config "pg$major" 2>/dev/null || true)"
  if [[ -z "$pg_config" ]]; then
    echo "error: pg$major is not initialized for this PGRX_HOME ($PGRX_HOME)." >&2
    echo "       run: cargo pgrx init --pg$major download" >&2
    return 1
  fi
  bindir="$("$pg_config" --bindir)"

  # pgrx derives the running port from base_port in PGRX_HOME/config.toml and
  # exposes no command to print it, so read it the way pgrx does. A stock
  # config.toml has no base_port key at all (only [configs]); pgrx falls back to
  # 28800 there, and so must this, or the caller dies outside a task worktree —
  # exactly the case the PGRX_HOME default above exists to support. `|| true`
  # keeps a missing file from tripping `set -e` before the fallback applies.
  local base_port
  base_port="$(awk '/^base_port/ { print $3 }' "$PGRX_HOME/config.toml" 2>/dev/null || true)"
  port=$(( ${base_port:-28800} + major ))

  # pgrx points the postmaster's unix socket at PGRX_HOME rather than /tmp, so
  # every client needs --host; without it psql looks in the default socket dir
  # and reports the server as not running.
  host="$PGRX_HOME"
}

# A query on the maintenance database of the running server pgenv_load found.
pgenv_psql() {
  "$bindir/psql" --host "$host" --port "$port" --dbname postgres -XAtq -v ON_ERROR_STOP=1 "$@"
}

# This machine's memory in kB; nothing if it cannot be told.
pgenv_ram_kb() {
  if [[ -r /proc/meminfo ]]; then
    awk '/^MemTotal:/ { print $2 }' /proc/meminfo
  else
    local bytes
    bytes="$(sysctl -n hw.memsize 2>/dev/null)" && echo "$((bytes / 1024))"
  fi
}

# Refuse a shared_buffers this machine cannot hold. Touches no server, so call it
# before starting one.
#
# Postgres cannot be left to refuse it: given a value far past the machine's memory
# it does not fail cleanly, it fills that memory setting up, and has taken the whole
# system down with it.
pgenv_check_shared_buffers() {
  local wanted="$1" ram_kb kb
  [[ -n "$wanted" ]] || return 0
  # Nine digits at most, so the arithmetic below cannot wrap around to something small.
  if [[ ! "$wanted" =~ ^([0-9]{1,9})(kB|MB|GB|TB)$ ]]; then
    echo "error: SHARED_BUFFERS must be up to nine digits and a unit, e.g. 1GB (got '$wanted')" >&2
    return 1
  fi
  kb="$((10#${BASH_REMATCH[1]}))"
  case "${BASH_REMATCH[2]}" in
    MB) kb=$((kb * 1024)) ;;
    GB) kb=$((kb * 1024 ** 2)) ;;
    TB) kb=$((kb * 1024 ** 3)) ;;
  esac
  ram_kb="$(pgenv_ram_kb || true)"
  if [[ ! "$ram_kb" =~ ^[0-9]+$ ]]; then
    echo "error: cannot tell how much memory this machine has, so not setting" \
         "SHARED_BUFFERS = $wanted" >&2
    return 1
  fi
  if ((kb > ram_kb)); then
    echo "error: SHARED_BUFFERS = $wanted is more than this machine's memory" \
         "($((ram_kb / 1024)) MB)" >&2
    return 1
  fi
}

# Start the server pgenv_load found, first dropping any shared_buffers this machine
# cannot hold that an interrupted run left in its configuration.
pgenv_start() {
  local conf="$PGRX_HOME/data-$PG/postgresql.auto.conf" stored=""
  if [[ -f "$conf" ]]; then
    stored="$(sed -n "s/^shared_buffers[[:space:]]*=[[:space:]]*'\{0,1\}\([^']*\)'\{0,1\}[[:space:]]*$/\1/p" "$conf" | tail -1)"
  fi
  if ! pgenv_check_shared_buffers "$stored" 2>/dev/null; then
    echo "==> removing shared_buffers = $stored, left in $conf" >&2
    sed -i '/^shared_buffers[[:space:]]*=/d' "$conf"
  fi
  cargo pgrx start "pg$PG" >/dev/null
}

# Give the running server the shared_buffers a benchmark asked for, e.g. 1GB.
#
# The setting only changes at a restart, so restart only when the running value is
# not the one asked for. Empty means "whatever the cluster's own config says":
# reset any value an earlier run left in postgresql.auto.conf.
pgenv_shared_buffers() {
  local wanted="$1" ok sql
  pgenv_check_shared_buffers "$wanted" || return 1
  if [[ -n "$wanted" ]]; then
    ok="$(pgenv_psql -v sb="$wanted" <<'SQL'
SELECT pg_size_bytes(current_setting('shared_buffers')) = pg_size_bytes(:'sb');
SQL
)"
    sql="ALTER SYSTEM SET shared_buffers = :'sb';"
  else
    ok="$(pgenv_psql <<'SQL'
SELECT NOT EXISTS (SELECT 1 FROM pg_file_settings
                   WHERE name = 'shared_buffers' AND sourcefile LIKE '%postgresql.auto.conf');
SQL
)"
    sql="ALTER SYSTEM RESET shared_buffers;"
  fi
  [[ "$ok" != "t" ]] || return 0

  echo "==> setting shared_buffers = ${wanted:-the cluster default} (restart)"
  pgenv_psql -v sb="$wanted" <<<"$sql" >/dev/null
  cargo pgrx stop "pg$PG" >/dev/null
  if ! cargo pgrx start "pg$PG" >/dev/null; then
    # ALTER SYSTEM already wrote the value, so every later start would fail the
    # same way -- including the run meant to reset it. Take it back out by hand.
    sed -i '/^shared_buffers[[:space:]]*=/d' "$PGRX_HOME/data-$PG/postgresql.auto.conf"
    cargo pgrx start "pg$PG" >/dev/null || true
    echo "error: Postgres would not start with shared_buffers = $wanted;" \
         "removed it from postgresql.auto.conf" >&2
    return 1
  fi
}
