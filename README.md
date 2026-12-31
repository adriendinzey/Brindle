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
    status    text,
    price     float8,
    embedding real[]
);

INSERT INTO products (tenant_id, status, price, embedding)
SELECT i % 10, CASE WHEN i % 3 = 0 THEN 'sold out' ELSE 'active' END,
       (i % 100)::float8, ARRAY[(i % 500)::real, (i / 500)::real]
FROM generate_series(1, 5000) i;

-- The filterable columns are KEY columns after the vector, not INCLUDE columns.
-- That distinction is the whole mechanism: PostgreSQL only matches a WHERE
-- clause to an index column that is part of the search key, so a qual on an
-- INCLUDE column never reaches the index and gets applied afterwards -- which is
-- the post-filtering this design exists to avoid.
CREATE INDEX products_embedding_idx
    ON products USING brindle (embedding, tenant_id, status, price);

SELECT id, price
FROM products
WHERE tenant_id = 7 AND status = 'active' AND price < 50
ORDER BY embedding <-> ARRAY[250, 10]::real[]
LIMIT 10;
```

`EXPLAIN` on that query should show `Index Scan using products_embedding_idx`
with an `Index Cond` — the predicate reaching the traversal. If it shows a
`Filter` instead, the qual is being applied after the search rather than during
it. (On a table this small PostgreSQL may prefer a sequential scan, which is the
right call; `SET enable_seqscan = off` to see the index plan.)

What can be filtered inside the index:

| Column type | Comparisons |
|---|---|
| `smallint`, `integer`, `bigint`, `real`, `double precision`, `boolean` | `=` `IN` `<` `<=` `>` `>=` |
| `date`, `timestamp`, `timestamptz` | `=` `IN` `<` `<=` `>` `>=` |
| `text`, `varchar`, `uuid`, enums | `=` `IN` |

Any other type is refused at `CREATE INDEX`, and any other comparison is applied
after the search. [docs/FILTERING.md](docs/FILTERING.md) § 3 has the details.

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
| 50% | **0.937** / 1.05 ms | 0.817 / 0.56 ms | 0.657 / 0.79 ms | 1.000 / 26.8 ms |
| 10% | **0.800** / 3.75 ms | 0.650 / 4.71 ms | 0.170 / 0.78 ms | 1.000 / 16.3 ms |
| 5% | **0.710** / 4.10 ms | 0.663 / 5.47 ms | 0.113 / 0.81 ms | 1.000 / 14.9 ms |
| 1% | **0.980** / 5.90 ms | 0.080 / 47.5 ms | 0.030 / 0.81 ms | 1.000 / 13.6 ms |

*recall@10 / median latency.* **Recall is the result.** Under a correlated
filter Brindle finds more of the true neighbours than either pgvector strategy
at every selectivity: at 1%, twelve times as many as iterative scan, in about an
eighth of the time. From 10% down, at this default beam, it is also faster than
both iterative scan and the exact scan. Even given its best scan budget, pgvector's
iterative scan stays below Brindle's recall at about 24 times its latency.

**Where it does not win.** With an *uncorrelated* filter, where matching rows are
sprinkled through every neighbourhood, pgvector's iterative scan is faster in every
measured cell: Brindle takes about 30% to 90% longer at the default beam, and up to
five times as long at a wide one. Its recall there is level, better or less than half
a point behind, except at 1% and the default beam, where it is further behind. How the
two compare depends on which pgvector build you draw, because its build is randomised
and Brindle's is not. With matches everywhere there is nothing for predicate-aware
traversal to be clever about.
With a wide beam (`ef_search` 256)
and a 1% filter of either kind, an exact scan is faster than Brindle. And under a
tight correlated filter post-filtering is the cheapest arm of all, while answering
a different, wrong question: 0.030<!--local,1,64,pgv_post,recall--> recall at 1%.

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
| query latency p50 | 0.50 ms | **0.39 ms** |
| recall@10 | **0.993** | 0.953 – 0.983 across 14 builds |
| index size | **73 MB** | 79 MB |
| build, default settings | **8.8 s** | 10.0 s |
| build, one process each | **20.2 s** | 25.7 s |

At the same `ef_search` Brindle takes about a quarter longer per query, and an eighth less
time to build. Its recall is higher on these rows: pgvector's randomised build lands
anywhere in that range, while Brindle's seeded one gives 0.993 every time.

The figures published with 0.1.0 were measured on a Postgres with assertions
compiled in, which hid part of that gap;
[docs/BENCHMARKS.md](docs/BENCHMARKS.md) explains, and compares 0.1.0 with 0.2.0.

That recall advantage does not carry over to public data. On
[SIFT1M](http://corpus-texmex.irisa.fr), a million real image descriptors, recall is
within half a point of pgvector's at every setting, Brindle takes 9–15% longer per query,
and both build in about 205 s:

![recall against queries per second on SIFT1M](docs/assets/sift1m.svg)

### What works

- `CREATE INDEX ... USING brindle` over `real[]` or `brindle_vector`, with L2,
  cosine and inner-product operator classes.
- Filtered search: a `WHERE` clause on an indexed attribute column is pushed
  into the graph traversal: equality and ranges on numbers, dates and timestamps,
  equality on text, `uuid` and enums, combined with `AND`. A qual the index cannot
  express is rechecked by the executor rather than dropped.
- Incremental `INSERT`, `VACUUM` integration, and `ef_search` / `m` /
  `ef_construction` / `gamma` as a GUC and index options.
- `inline_attributes` (on by default) keeps filterable values beside each graph
  edge, so testing a filter needs no extra page. `WITH (inline_attributes = off)`
  gives a smaller index, slower filters and slightly faster unfiltered queries.
- A scan that returns *every* row matching a qual agrees with a sequential scan
  of the same query, including for rows whose vector is `NULL`, or all zeros under
  cosine — those cannot be ranked, so they are stored beside the graph rather than
  in it. A *ranked* scan omits them.
- A ranked scan returns at most `brindle.ef_search` rows, 64 by default. A query that
  needs more is answered by reading the whole table, which is complete but slow on a
  large one. That is a `LIMIT` above the setting, no `LIMIT`, or a `WHERE` on a column
  outside the index expected to leave too few of them. `SET brindle.ef_search` higher, or
  put the column in the index, and it uses the index. A join that drops rows is not
  allowed for: raise `ef_search` there yourself.
- Hybrid vector + full-text ranking with `brindle_hybrid()`.
- The index lives in Postgres pages and is read through the shared buffer
  cache, as pgvector's is. Every page change is WAL-logged, so the index
  survives a crash and reaches replicas.

### What does not

- **Attribute columns make the index bigger**: about 288 bytes a row each at the
  default `m`, so 76 MB becomes 138 MB for 100 000 rows of 128 dimensions with two
  of them. `inline_attributes = off` avoids it.
- **Writes to one index are serialized.** Concurrent `INSERT`s into the same
  indexed table queue behind each other for the length of each row's insert;
  reads are never blocked. A bulk load is far faster as `COPY` followed by
  `CREATE INDEX` than as inserts into an existing index.
- **`VACUUM` does not reclaim space.** It tombstones deleted rows in place, so an
  index under heavy churn grows until it is rebuilt with `REINDEX`.
- **On some data a ranked scan can't reach a few of the rows**, however high
  `brindle.ef_search` is. Most data sets measured have none or almost none. The worst was
  50 000 GloVe word vectors: 0.8% under L2, 0.1% by inner product. `docs/BENCHMARKS.md` has
  [the figures](docs/BENCHMARKS.md#inner-product-with-rows-of-different-lengths).
- **Quantization is not in the index yet.** RaBitQ 1-bit codes with exact
  re-rank are implemented and tested in the core crate
  (`crates/brindle-core/src/quantize.rs`), but the index still stores vectors at
  full `float4` width.
- Recall is a property of the dataset as much as the index: on a *uniform*
  128-dimensional fixture, recall@10 is 0.361 at `ef_search = 64` — and pgvector
  scores 0.354 on the same data, because distances concentrate and a greedy
  graph walk has no gradient to follow. `docs/BENCHMARKS.md` measures this
  directly rather than quietly picking a friendlier fixture.

## Development

Setup and build: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Design and
rationale: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and
[docs/FILTERING.md](docs/FILTERING.md). Code conventions:
[docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md).

## License

PostgreSQL License (matches the pgvector ecosystem). See `LICENSE`.
