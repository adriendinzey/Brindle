#!/usr/bin/env bash
#
# Set up a Postgres to benchmark against: the version pgrx manages, built from
# the same source with the same options minus the debugging ones, plus pgvector.
#
# `cargo pgrx init` builds its Postgres with assertions on (--enable-cassert, and
# USE_ASSERT_CHECKING again through CPPFLAGS) and with every allocation filled
# with random bytes (RANDOMIZE_ALLOCATED_MEMORY). That is right for tests and
# wrong for timing: it adds work to every buffer pin, lock and allocation, for
# Brindle, pgvector and a plain sequential scan alike, but not in the same
# proportion, so it skews comparisons as well as absolute numbers.
#
# Usage:
#   scripts/bench_postgres.sh                  # build into ~/.pgrx-bench
#   BENCH_PGRX_HOME=~/.pgrx-bench scripts/bench_index.sh
#
# Knobs (environment):
#   PG               major version                       (default 17)
#   BENCH_PGRX_HOME  where the install and cluster go    (default ~/.pgrx-bench)
#   PGVECTOR_REF     pgvector git tag                    (default v0.8.0)

set -euo pipefail

PG="${PG:-17}"
PGVECTOR_REF="${PGVECTOR_REF:-v0.8.0}"
home="${BENCH_PGRX_HOME:-$HOME/.pgrx-bench}"

managed="$(PGRX_HOME="$HOME/.pgrx" cargo pgrx info pg-config "pg$PG")"
version="$("$managed" --version | awk '{print $2}')"
source_dir="$(cd "$(dirname "$managed")/../.." && pwd)"
if [[ ! -x "$source_dir/configure" ]]; then
  echo "error: no Postgres source at $source_dir; this needs a Postgres that" \
       "'cargo pgrx init --pg$PG download' built" >&2
  exit 1
fi

prefix="$home/$version"
build="$home/src-$version"
mkdir -p "$home"

# Marks a finished install: an interrupted one also leaves a bin/postgres behind.
complete="$prefix/.brindle-bench-complete"
if [[ ! -f "$complete" ]]; then
  echo "==> building Postgres $version without assertions into $prefix"
  rm -rf "$build" "$prefix"
  mkdir -p "$build"
  tar -C "$source_dir" --exclude=./pgrx-install -cf - . | tar -C "$build" -xf -
  # The managed build's own options, less the debugging ones. pgrx passes no
  # CPPFLAGS but those.
  flags=()
  while IFS= read -r flag; do
    case "$flag" in
      --enable-cassert | CPPFLAGS=* | --prefix=* | "") ;;
      *) flags+=("$flag") ;;
    esac
  done < <("$managed" --configure | xargs -n1)
  # Joined with && because `set -e` does nothing inside a command tested by ||.
  (
    cd "$build" &&
      { make distclean >/dev/null 2>&1 || true; } &&
      ./configure --prefix="$prefix" "${flags[@]}" >"$home/configure.log" 2>&1 &&
      make -j"$(nproc)" >"$home/make.log" 2>&1 &&
      make install >"$home/install.log" 2>&1
  ) || { echo "error: the build failed; see the logs in $home" >&2; exit 1; }
  touch "$complete"
  rm -rf "$build"
fi

# Ask the server rather than trust the flags it was configured with.
probe="$(mktemp -d)"
trap 'rm -rf "$probe"' EXIT
"$prefix/bin/initdb" --auth=trust --no-sync -D "$probe/data" >/dev/null
assertions="$("$prefix/bin/postgres" -D "$probe/data" -C debug_assertions)"
if [[ "$assertions" != "off" ]]; then
  echo "error: $prefix still has assertions compiled in (debug_assertions =" \
       "$assertions); remove it and run this again" >&2
  exit 1
fi

# Written last, with the tag it was built from, so asking for another rebuilds it.
pgvector_built="$prefix/.brindle-bench-pgvector"
if [[ "$(cat "$pgvector_built" 2>/dev/null || true)" != "$PGVECTOR_REF" ]]; then
  echo "==> building pgvector $PGVECTOR_REF"
  rm -rf "$home/pgvector"
  git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$PGVECTOR_REF" \
    https://github.com/pgvector/pgvector "$home/pgvector"
  make -C "$home/pgvector" -j"$(nproc)" PG_CONFIG="$prefix/bin/pg_config" >"$home/pgvector.log" 2>&1
  make -C "$home/pgvector" install PG_CONFIG="$prefix/bin/pg_config" >>"$home/pgvector.log" 2>&1
  echo "$PGVECTOR_REF" >"$pgvector_built"
fi

# Ports of its own, clear of pgrx's default and of the worktree sandboxes. Only
# this major's line is replaced, so several can be set up side by side.
config="$home/config.toml"
if [[ ! -f "$config" ]]; then
  printf 'base_port = 47800\nbase_testing_port = 47900\n\n[configs]\n' >"$config"
fi
sed -i "/^pg$PG = /d" "$config"
echo "pg$PG = \"$prefix/bin/pg_config\"" >>"$config"

echo "ready: BENCH_PGRX_HOME=$home scripts/bench_index.sh"
