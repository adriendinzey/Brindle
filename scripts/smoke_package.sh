#!/usr/bin/env bash
#
# Load a packaged release into an official Postgres image and use it.
#
#   scripts/smoke_package.sh <package.tar.gz> <image>...
#   scripts/smoke_package.sh brindle-0.1.0-pg17-linux-x86_64.tar.gz postgres:17.0 postgres:17
#
# Building a package proves nothing about loading it. A library compiled against
# a newer minor release can need functions an older server does not export, and
# one built on a newer distribution can need a newer glibc; either way CREATE
# EXTENSION fails on someone else's machine and nowhere here. So: the oldest and
# the newest image of each major, not just the one that happens to be current.

set -euo pipefail

if [[ $# -lt 2 ]]; then
  sed -n '3,6s/^# \{0,1\}//p' "$0" >&2
  exit 2
fi
package="$1"
shift

root="$(mktemp -d)"
container=""
cleanup() {
  [[ -z "$container" ]] || docker rm --force "$container" >/dev/null 2>&1 || true
  rm -rf "$root"
}
trap cleanup EXIT
tar -C "$root" -xzf "$package"

# Every release a user may be updating from. ALTER EXTENSION brindle UPDATE needs a
# script in sql/ leading on from each.
released=(0.1.0 0.2.0 0.2.1 0.3.0 0.4.0 0.5.0)

failed=0
for image in "$@"; do
  container="$(docker run --quiet --detach --memory 1g --env POSTGRES_HOST_AUTH_METHOD=trust "$image")"
  psql() { docker exec -i "$container" psql -U postgres -h 127.0.0.1 -XAtq -v ON_ERROR_STOP=1 "$@"; }
  # The image starts a temporary server to initialize itself, on the socket only,
  # so a TCP connection means the real one is up.
  for _ in $(seq 60); do
    psql -c 'SELECT 1' >/dev/null 2>&1 && break
    sleep 1
  done
  docker cp --quiet "$root/." "$container:/"

  # Enough to call into the library both ways: from SQL functions, and from the
  # index build, insert and scan.
  if answer="$(psql 2>&1 <<'SQL'
CREATE EXTENSION brindle;
CREATE TABLE t (id int, embedding brindle_vector, bucket int);
INSERT INTO t SELECT i, format('[%s,%s,1]', i, i % 7)::brindle_vector, i % 5 FROM generate_series(1, 200) i;
CREATE INDEX t_idx ON t USING brindle (embedding, bucket);
INSERT INTO t VALUES (201, '[50.1,1,1]', 0);
SET enable_seqscan = off;
SELECT string_agg(id::text, ',') FROM (
    SELECT id FROM t WHERE bucket = 0 ORDER BY embedding <-> '[50,1,1]' LIMIT 3) s;
SQL
  )" && [[ "$answer" == "50,201,45" ]]; then
    for old in "${released[@]}"; do
      if [[ "$(psql -c "SELECT path IS NOT NULL FROM pg_extension_update_paths('brindle')
                        WHERE source = '$old' AND target = (SELECT extversion FROM pg_extension
                                                            WHERE extname = 'brindle')")" != "t" ]]; then
        echo "FAIL  $image: no update path from $old"
        failed=1
      fi
    done
    echo "ok    $image ($(psql -c 'SHOW server_version'))"
  else
    echo "FAIL  $image: $answer"
    failed=1
  fi
  docker rm --force "$container" >/dev/null
  container=""
done
exit "$failed"
