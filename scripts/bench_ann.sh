#!/usr/bin/env bash
#
# Recall@k against queries per second on a public dataset, Brindle and pgvector
# side by side: the standard ANN comparison.
#
# The dataset is SIFT1M (http://corpus-texmex.irisa.fr): one million 128-d image
# descriptors, 10 000 queries, and the exact neighbors of each query as published
# by its authors. It is downloaded once, checked against a pinned hash, and kept
# in ~/.cache/brindle-bench.
#
# Usage:
#   scripts/bench_postgres.sh                                   # once
#   BENCH_PGRX_HOME=~/.pgrx-bench scripts/bench_ann.sh          # about 35 minutes
#
# A run at the default settings redraws docs/assets/sift1m.svg from what it measured.
#
# Knobs (environment):
#   QUERIES  how many of the 10 000 queries to measure recall over (default 10000)
#   TIMED    how many of those to time, in each of five passes     (default 500)
#   REUSE    set to 1 to time again on what the last run built, about 3 minutes.
#            ROWS, QUERIES, K, M and EFC are then that run's
#   JOBS     connections computing recall at once                  (default 4)
#   ROWS     index only the first so many base vectors, to try the harness. The
#            published neighbors do not apply to a subset, so the true ones are
#            computed by brute force: keep QUERIES small  (default: all 1000000)
#   K        neighbors requested per query, at most 100, which is how many the
#            dataset's ground truth lists            (default 10)
#   M, EFC   build parameters, given to both engines (default 16, 64)
#   SHARED_BUFFERS  the server's shared_buffers      (default 3GB: both indexes
#            and both tables, so neither engine reads from disk). A build takes
#            up to 2GB more; the whole run stays under 6GB.
#   PG       Postgres major                          (default 17)
#
# This is unfiltered search, where Brindle does not claim an advantage. The
# filtered comparison is SELECTIVITY=1 scripts/bench_index.sh.

set -euo pipefail

QUERIES="${QUERIES:-10000}"
TIMED="${TIMED:-500}"
JOBS="${JOBS:-4}"
ROWS="${ROWS:-1000000}"
K="${K:-10}"
M="${M:-16}"
EFC="${EFC:-64}"
PG="${PG:-17}"
SHARED_BUFFERS="${SHARED_BUFFERS:-3GB}"

url="ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz"
sha256="92f1270c5e3a0cb46b89983e72b0511e4df065c31a9fa0276d8c9b1fca5bc81a"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

# shellcheck disable=SC1091
. "$repo_root/scripts/lib/pgenv.sh"
pgenv_check_shared_buffers "$SHARED_BUFFERS"

if ((K > 100)); then
  echo "error: K is at most 100, the neighbors the dataset lists per query (got $K)" >&2
  exit 1
fi

# Both steps finish under another name and are renamed into place, so an
# interrupted one is redone rather than used.
cache="${XDG_CACHE_HOME:-$HOME/.cache}/brindle-bench"
if [[ ! -d "$cache/sift" ]]; then
  mkdir -p "$cache"
  archive="$cache/sift.tar.gz"
  if [[ ! -f "$archive" ]]; then
    echo "==> downloading SIFT1M (161 MB)"
    curl --fail --silent --show-error -o "$archive.part" "$url"
    if ! echo "$sha256  $archive.part" | sha256sum --check --quiet; then
      rm -f "$archive.part"
      echo "error: $url is not the file this benchmark was written for" >&2
      exit 1
    fi
    mv "$archive.part" "$archive"
  fi
  rm -rf "$cache/unpacking"
  mkdir "$cache/unpacking"
  tar -C "$cache/unpacking" -xzf "$archive" \
    sift/sift_base.fvecs sift/sift_query.fvecs sift/sift_groundtruth.ivecs
  mv "$cache/unpacking/sift" "$cache/sift"
  rmdir "$cache/unpacking"
fi

pgenv_load "$repo_root" "$PG" "${BENCH_PGRX_HOME:-}"

echo "==> installing the extension into pg$PG"
cargo pgrx install --release --pg-config "$pg_config" >/dev/null
echo "==> starting pg$PG (port $port)"
pgenv_start
run() { "$bindir/psql" --host "$host" --port "$port" --no-psqlrc --quiet -v ON_ERROR_STOP=1 "$@"; }
pgenv_shared_buffers "$SHARED_BUFFERS"

assertions="$(pgenv_psql <<<'SHOW debug_assertions')"
if [[ "$assertions" == "on" ]]; then
  echo "warning: this Postgres has assertions on; do not publish these numbers" \
       "(see scripts/bench_postgres.sh)" >&2
fi

db="brindle_ann"
if [[ "${REUSE:-0}" == "1" ]]; then
  IFS='|' read -r ROWS QUERIES K M EFC < <(
    run --dbname "$db" -XAtc 'SELECT rows, queries, k, m, efc FROM ann_run'
  ) || { echo "error: no finished build to reuse; run without REUSE first" >&2; exit 1; }
fi

cat <<INFO

SIFT1M, recall@$K against QPS
  commit   $(git rev-parse --short HEAD)$([[ -n "$(git status --porcelain)" ]] && echo ' (dirty tree)')
  postgres $("$bindir/postgres" --version | awk '{print $3}'), shared_buffers $SHARED_BUFFERS, assertions $assertions
  build    m = $M, ef_construction = $EFC on both sides
  rows     $ROWS x 128 dims
  queries  $QUERIES for recall; 5 passes of $TIMED for speed, one connection
INFO

if [[ "${REUSE:-0}" != "1" ]]; then
  "$bindir/dropdb" --host "$host" --port "$port" --if-exists "$db" >/dev/null 2>&1 || true
  "$bindir/createdb" --host "$host" --port "$port" "$db"
  echo "==> loading"
  run --dbname "$db" <<'SQL'
CREATE EXTENSION brindle;
CREATE EXTENSION vector;
CREATE TABLE ann_base (id int, embedding brindle_vector);
CREATE TABLE ann_query (id int, embedding brindle_vector);
CREATE TABLE ann_truth (id int PRIMARY KEY, ids int[]);
SQL
  fv() { python3 benches/ann/fvecs.py "$@"; }
  fv vectors "$cache/sift/sift_base.fvecs" "$ROWS" | run --dbname "$db" -c 'COPY ann_base FROM STDIN'
  fv vectors "$cache/sift/sift_query.fvecs" "$QUERIES" | run --dbname "$db" -c 'COPY ann_query FROM STDIN'
  if [[ "$ROWS" == 1000000 ]]; then
    fv truth "$cache/sift/sift_groundtruth.ivecs" "$QUERIES" | run --dbname "$db" -c 'COPY ann_truth FROM STDIN'
  else
    run --dbname "$db" -v k="$K" <<'SQL'
INSERT INTO ann_truth
SELECT q.id, ARRAY(SELECT b.id FROM ann_base b
                   ORDER BY brindle_vector_l2_distance(b.embedding, q.embedding) LIMIT :k)
FROM ann_query q;
SQL
  fi

  echo "==> building"
  run --dbname "$db" -v k="$K" -v m="$M" -v efc="$EFC" -f benches/sql/ann.sql

  # Recall is the same however busy the machine is, so this half can share it. The
  # widest beams go first, so the slowest calls do not end up alone at the end.
  echo "==> recall, $JOBS connections"
  run --dbname "$db" -XAtc "SELECT format('CALL recall_%s(%s)', engine, ef) FROM ann_points ORDER BY ef DESC" \
    | xargs -P "$JOBS" -I{} "$bindir/psql" --host "$host" --port "$port" --dbname "$db" \
        --no-psqlrc --quiet -v ON_ERROR_STOP=1 -c '{}'
  # Last, so that it marks a build REUSE can time again.
  run --dbname "$db" -c "CREATE TABLE ann_run AS SELECT $ROWS AS rows, $QUERIES AS queries, $K AS k, $M AS m, $EFC AS efc"
fi

echo "==> speed, one connection"
# Written by the server, so to a directory it can write to.
chart_csv="$(mktemp -t brindle-ann-XXXXXX.csv)"
run --dbname "$db" -v k="$K" -v timed="$TIMED" -v chart_csv="$chart_csv" -f benches/sql/ann_sweep.sql
echo "    raw numbers: $chart_csv"
# Only a run at the published settings may replace the published chart.
if [[ "$ROWS $QUERIES $TIMED $K $M $EFC $assertions" == "1000000 10000 500 10 16 64 off" ]]; then
  python3 benches/ann/chart.py "$chart_csv" docs/assets/sift1m.svg "$K" \
    "SIFT1M, 1,000,000 x 128, m=$M, ef_construction=$EFC on both sides; each point is one ef_search, up to 512"
  echo "==> chart written to docs/assets/sift1m.svg"
fi

echo "==> done. Postgres is still running; stop it with:"
echo "    PGRX_HOME=$PGRX_HOME cargo pgrx stop pg$PG"
