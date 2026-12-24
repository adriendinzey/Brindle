# Brindle

**Filter-aware, hybrid vector search for PostgreSQL — written in Rust & fully vibe-coded from scratch.**

[![CI](https://github.com/adriendinzey/Brindle/actions/workflows/ci.yml/badge.svg)](https://github.com/adriendinzey/Brindle/actions/workflows/ci.yml)
[![PostgreSQL 16 | 17](https://img.shields.io/badge/PostgreSQL-16%20%7C%2017-336791)](https://www.postgresql.org/)
[![License: PostgreSQL](https://img.shields.io/badge/License-PostgreSQL-blue)](LICENSE)

Brindle is a PostgreSQL extension for approximate nearest-neighbor (ANN) vector
search whose design goal is the query production RAG and search systems actually
issue:

```sql
-- "Find the 10 most semantically similar products under $50 for this tenant"
SELECT id, name
FROM products
WHERE tenant_id = 42 AND price < 50      -- structured predicate
ORDER BY embedding <-> $1                 -- vector similarity
LIMIT 10;
```

Plain HNSW indexes degrade badly on queries like this: filtering *after* the
graph search throws away most of the candidates the index worked to find, while
filtering *before* it means the index isn't used at all. Brindle pushes the
predicate **into** the graph traversal, so the search budget is spent on rows
that can actually be answers and recall stays high under selective filters.

> **Status: working, and not production-ready.** A learning-grade project built
> in the open. Vector search, filtered vector search and hybrid (vector +
> full-text) ranking work end to end from SQL, on an index stored in Postgres
> pages and WAL-logged, so it survives a crash and reaches replicas.
> Quantization exists as a tested core module; the index does not use it yet.
> Filtered queries got much slower when the index moved to paged storage; a fix
> has since recovered most of that, and
> [Does it actually work?](#does-it-actually-work) has the numbers.
> [docs/ROADMAP.md](docs/ROADMAP.md) tracks what is built,
> [docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the measured numbers, and the
> honest caveats are in **[Where it stands](#where-it-stands)** below.

## Why another Postgres vector extension?

The space is mature — [pgvector](https://github.com/pgvector/pgvector),
[pgvectorscale](https://github.com/timescale/pgvectorscale), and
[VectorChord](https://github.com/tensorchord/VectorChord) are all excellent.
Brindle deliberately does **not** compete on raw QPS or quantization. It targets
the one thing they all still handle awkwardly: **arbitrary metadata filtering
combined with vector search**, plus hybrid lexical + semantic ranking in a single
SQL call. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full rationale and
competitive analysis.

## Design pillars

1. **Filter-aware traversal** — an [ACORN](https://arxiv.org/abs/2403.04871)-style
   HNSW that keeps the matching-node subgraph navigable under predicates.
   ([docs/FILTERING.md](docs/FILTERING.md))
2. **Hybrid ranking** — vector + PostgreSQL full-text, fused with Reciprocal
   Rank Fusion, in one call: `brindle_hybrid()`.
3. **Honest engineering** — `Result`-based error handling, no `unwrap()` in hot
   paths, zero-allocation distance kernels, benchmark-driven claims.
4. **Drop-in friendly** — its own `brindle_vector` type speaks pgvector's text
   format and operators (`<->`, `<=>`, `<#>`), and `real[]` columns index
   directly, so moving over is low-friction and pulls in no other extension.

## Quick start (dev)

Brindle is built with [`pgrx`](https://github.com/pgcentralfoundation/pgrx).
Building is best done on Linux / WSL2 / macOS (not native Windows). On
Windows, clone and build inside WSL2 on the Linux filesystem (`~/code/...`),
not under `/mnt/c`: `cargo` over the 9P mount is commonly 5–10× slower.

```bash
# one-time toolchain setup
cargo install --locked cargo-pgrx
cargo pgrx init                      # downloads & builds dev Postgres versions

# from the repo root
cargo pgrx run pg17                  # builds + drops you into psql with brindle loaded
```

Then, in the `psql` session it opens:

```sql
CREATE EXTENSION brindle;

CREATE TABLE products (
    id        bigserial PRIMARY KEY,
    tenant_id int,
    price     float8,
    embedding real[]
);

INSERT INTO products (tenant_id, price, embedding)
SELECT i % 10, (i % 100)::float8, ARRAY[(i % 500)::real, (i / 500)::real]
FROM generate_series(1, 5000) i;

-- The filterable columns are KEY columns after the vector, not INCLUDE columns.
-- That distinction is the whole mechanism: PostgreSQL only matches a WHERE
-- clause to an index column that is part of the search key, so a qual on an
-- INCLUDE column never reaches the index and gets applied afterwards -- which is
-- the post-filtering this design exists to avoid.
CREATE INDEX products_embedding_idx
    ON products USING brindle (embedding, tenant_id, price);

SELECT id, price
FROM products
WHERE tenant_id = 7 AND price < 50
ORDER BY embedding <-> ARRAY[250, 10]::real[]
LIMIT 10;
```

`EXPLAIN` on that query should show `Index Scan using products_embedding_idx`
with an `Index Cond` — the predicate reaching the traversal. If it shows a
`Filter` instead, the qual is being applied after the search rather than during
it. (On a table this small PostgreSQL may prefer a sequential scan, which is the
right call; `SET enable_seqscan = off` to see the index plan.)

Filterable columns must have a brindle operator class, which ships for `bool`,
`int2`, `int4`, `int8`, `float4` and `float8`. Text labels and timestamps are
refused at `CREATE INDEX` rather than silently ignored — see
[docs/FILTERING.md](docs/FILTERING.md) § 3 for the supported predicate shapes.

Full setup notes (toolchain, the WSL2 native-filesystem loop, and parallel
development) live in [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Hybrid search

`brindle_hybrid()` runs a Brindle vector search and a Postgres full-text search
over the same table and fuses their *ranks* with Reciprocal Rank Fusion, so a
row both signals agree on outranks a row only one of them likes:

```sql
SELECT h.id, h.score, h.vector_rank, h.text_rank
FROM brindle_hybrid(
         'products', 'id', 'embedding', 'tsv',   -- table; id, vector, text columns
         'wireless headphones',                  -- full-text query
         '[0,0.7,0.9,0.6,0,0,0.8,0]'::brindle_vector,
         k => 5, config => 'english'
     ) AS h;
```

The vector column must be a `brindle_vector` with a Brindle index on it: the
distance operator is read from that index's operator class, so the vector side
orders the way the index does. The text column can be a `tsvector` or plain
text. `vector_rank` and `text_rank` show which signal surfaced each row (`NULL`
means that side missed it).

**[examples/rag/](examples/rag/README.md)** is a five-minute walkthrough of
filtered and hybrid retrieval on a 16-row catalog with checked-in embeddings
(no model, no API key), showing the exact output of every query.

## Does it actually work?

The design targets recall under a filter that correlates with the embedding — a
category that tracks content, a price band that tracks product type, a tenant
that tracks topic. On 100 000 rows × 128 dimensions at the default `ef_search`,
same rows and same ground truth on every side:

![recall and latency against predicate selectivity](docs/assets/selectivity.svg)

| rows matching the filter | Brindle | pgvector iterative | pgvector post-filter | exact scan |
|---|---|---|---|---|
| 50% | **0.940** / 1.42 ms | 0.843 / 0.91 ms | 0.690 / 1.00 ms | 1.000 / 30.3 ms |
| 10% | **0.770** / 3.97 ms | 0.663 / 5.61 ms | 0.173 / 1.04 ms | 1.000 / 17.7 ms |
| 5% | **0.693** / 4.34 ms | 0.627 / 6.10 ms | 0.117 / 1.01 ms | 1.000 / 15.9 ms |
| 1% | **0.940** / 6.71 ms | 0.113 / 55.2 ms | 0.033 / 1.04 ms | 1.000 / 14.5 ms |

*recall@10 / median latency.* **Recall is the result.** Under a correlated
filter Brindle finds more of the true neighbours than either pgvector strategy
at every selectivity — at 1%, eight times as many as iterative scan, in about an
eighth of the time — and from 10% down, at this default beam, it is also faster
than both iterative scan and the exact scan. Even given its best scan budget, pgvector's iterative
scan stays below Brindle's recall at more than twenty times its latency.

**Latency, after a regression and a fix.** Moving the index into Postgres pages
first made filtered search far slower: every predicate check became a buffer
read, and the traversal re-read nodes it had already seen. A filtered search now
reads each row and neighbour list at most once, which brought the latencies
above back under the exact scan without changing a single result. It is still
about twice what the earlier in-memory format measured at 1%, and with a wide
beam (`ef_search` 256) the 1% query is slower than the exact scan;
[docs/BENCHMARKS.md](docs/BENCHMARKS.md#filtered-search-the-regression-and-the-fix)
has the mechanism, the before-and-after figures and what is left.

**Where it does not win.** With an *uncorrelated* filter — matching rows
sprinkled through every neighbourhood — pgvector's iterative scan matches or
beats Brindle's recall in six of the eight measured cells and is faster in all
of them. It should win there: with matches everywhere there is nothing for
predicate-aware traversal to be clever about. Under either filter,
post-filtering is the cheapest arm at every tight point with the default beam,
while answering a different, wrong question — 0.033<!--local,1,64,pgv_post,recall--> recall at 1% correlated. pgvector's build is randomised, so its columns move between builds while
Brindle's do not.

The method, the full sweep at two `ef_search` points, the build-to-build range,
and the caveats are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), regenerated by
one command.

## Where it stands

Unfiltered, on the same 100 000 rows × 128 dimensions (clustered), against
pgvector 0.8.0 on the same rows, queries and ground truth at matched
`m`/`ef_construction` ([docs/BENCHMARKS.md](docs/BENCHMARKS.md) has the method
and the caveats):

| `ef_search` = 64 | Brindle | pgvector |
|---|---|---|
| query latency p50 | 0.62 ms | **0.55 ms** |
| recall@10 | 0.966 | 0.954 – 0.990 across 15 builds |
| index size | **73 MB** | 79 MB |
| build (single-threaded both sides) | 108 s | **39 s** |

Both indexes are read through the shared buffer cache, so this is like storage
against like: no cold first query and no per-connection copy on either side.
Brindle is within about an eighth of pgvector's latency and builds about 2.8×
slower, single-threaded. On recall, this run's pgvector build is ahead — 0.986
against 0.966 at `ef_search` 64 — but pgvector's randomised build lands anywhere
in the range above, while Brindle's seeded one gives 0.966 every time.

### What works

- `CREATE INDEX ... USING brindle` over `real[]` or `brindle_vector`, with L2,
  cosine and inner-product operator classes.
- Filtered search: a `WHERE` clause on an indexed attribute column is pushed
  into the graph traversal (equality and ranges on the numeric types above,
  combined with `AND`). A qual the index cannot express is rechecked by the
  executor rather than dropped.
- Incremental `INSERT`, `VACUUM` integration, and `ef_search` / `m` /
  `ef_construction` / `gamma` as a GUC and index options.
- `inline_attributes` (on by default) keeps filterable values beside each graph
  edge, so testing a filter needs no extra page. `WITH (inline_attributes = off)`
  gives a smaller index, slower filters and slightly faster unfiltered queries.
- A scan that returns *every* row matching a qual agrees with a sequential scan
  of the same query, including for rows whose vector is `NULL` — those cannot be
  ranked, so they are stored beside the graph rather than in it. A *ranked* scan
  omits them, and returns at most `brindle.ef_search` rows in any case.
- Hybrid vector + full-text ranking with `brindle_hybrid()`.
- The index lives in Postgres pages and is read through the shared buffer
  cache, as pgvector's is. Every page change is WAL-logged, so the index
  survives a crash and reaches replicas.

### What does not

- **Filtered queries are slower than before paged storage** — about twice the
  earlier in-memory format's latency at a tight correlated filter, and slower
  than pgvector's iterative scan under an uncorrelated one. See
  [Does it actually work?](#does-it-actually-work).
- **Writes to one index are serialized.** Concurrent `INSERT`s into the same
  indexed table queue behind each other for the length of each row's insert;
  reads are never blocked. A bulk load is far faster as `COPY` followed by
  `CREATE INDEX` than as inserts into an existing index.
- **`VACUUM` does not reclaim space.** It tombstones deleted rows in place, so an
  index under heavy churn grows until it is rebuilt with `REINDEX`.
- **Quantization is not in the index yet.** RaBitQ 1-bit codes with exact
  re-rank are implemented and tested in the core crate
  (`crates/brindle-core/src/quantize.rs`), but the index still stores vectors at
  full `float4` width.
- Recall is a property of the dataset as much as the index: on a *uniform*
  128-dimensional fixture, recall@10 is 0.375 at `ef_search = 64` — and pgvector
  scores 0.373 on the same data, because distances concentrate and a greedy
  graph walk has no gradient to follow. `docs/BENCHMARKS.md` measures this
  directly rather than quietly picking a friendlier fixture.

## Development

Setup and build: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Design and
rationale: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/FILTERING.md](docs/FILTERING.md). Code conventions:
[docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md).

## License

PostgreSQL License (matches the pgvector ecosystem). See `LICENSE`.
