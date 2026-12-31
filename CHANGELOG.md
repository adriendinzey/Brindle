# Changelog

All notable, user-visible changes to Brindle are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versioning follows [Semantic Versioning](https://semver.org/) (pre-1.0, so minor
versions may break).

## [Unreleased]

**If you have an index `USING brindle (… brindle_vector_ip_ops)` and the vectors are not all
equally long, `REINDEX` it.** This shows the shortest and longest squared length. If the two
are about equal, as they are for normalized embeddings, you have nothing to do.

```sql
SELECT min(-(embedding <#> embedding)) AS shortest,
       max(-(embedding <#> embedding)) AS longest FROM docs;
```

### Fixed

- **Inner product indexes find rows of every length.** If the vectors differed in length, no
  search could reach many of the shorter ones, whatever `brindle.ef_search` was, and some
  searches missed most of the right rows. On 50 000 vectors from music recommendations (Last.fm)
  95% of the rows were out of reach and recall@10 was 0.22. Now 0.06% are, and recall is 0.99.
  How bad it was depends on the data: with lengths that vary by 2% it was 0.2% of the rows.
  An index built by an earlier version stays as it was until a `REINDEX`. Indexes for L2 and
  cosine, and for vectors of one length, come out the same as before, byte for byte.
- **Filtered searches find the right cluster when there are many small ones.** With 100 000
  rows in 1 000 clusters, one search in nine under a filter that a tenth of the rows pass came
  back with nothing right, and a higher `brindle.ef_search` hardly helped. Now it is one in
  220, and recall@10 at the default setting is 0.987 instead of 0.867. Existing indexes gain
  without a `REINDEX`, and searches without a filter are unchanged. A filtered search takes
  up to 5% longer for it at the same setting.
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md#looking-further-under-a-filter) has the figures.

### Changed

- **Inner product indexes on vectors of different lengths take longer to build,** two to three
  times the CPU time on most of the data measured, and inserts into them take longer too. Each
  row is now linked in two ways. Recall on GloVe word vectors is half a point lower at the
  default `ef_search`. [docs/BENCHMARKS.md](docs/BENCHMARKS.md#inner-product-with-rows-of-different-lengths)
  has the figures.
- **Filters that keep a fifth of the rows or more find more of them.** Such a search could
  miss rows that filtering after an ordinary search would have found, and raising
  `brindle.ef_search` hardly helped. On 100 000 rows in 1 000 clusters, recall@10 with a 20%
  filter goes from 0.90 to 0.99 at the default setting. Most of these searches take 10 to
  40% longer there on average, and less than that with a higher `brindle.ef_search`. Filters
  that keep 5% or less take about as long as before, and some of those find more too. This
  needs no `REINDEX`.
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md#broad-filters-led-by-the-nearest-rows) has the
  figures.

## [0.5.1] - 2026-12-30

Rows with the same vector are all found, and indexes build faster.

**Upgrading:** install the new package, then run `ALTER EXTENSION brindle UPDATE;` in
each database that uses it and reconnect. Existing indexes keep working. Coming from 0.4.0
or earlier, also read the upgrade notes under [0.5.0](#050---2026-12-28).

**If a table has many rows with the same vector, `REINDEX` its index.** This lists the
vectors that more than 30 rows share. If it returns nothing, you have nothing to do. (For an
index built `WITH (m = …)` below 16, look for more than `2 * m` rows instead of 30.)

```sql
SELECT count(*) AS copies, min(ctid) AS example FROM docs
GROUP BY embedding::text HAVING count(*) > 30 ORDER BY copies DESC LIMIT 10;
```

### Fixed

- **Rows with the same vector are all found, and no longer hide other rows.** Boilerplate
  text, default values and documents loaded twice all give such rows. Past the first 30 to
  50, a search could not find them whatever `brindle.ef_search` was, and a search for
  something else could end among them and return nothing else. With 10 000 identical rows
  among 100 000, a search for 1 000 of them now finds 1 000 instead of 46, and recall@10 for
  other queries is 0.995 instead of 0.869. An index built by an earlier version stays as it
  was until a `REINDEX`, and does not find copies inserted since either. Tables without such
  rows get the same index as before and the same answers.

### Changed

- **Index builds are faster:** 40% less time for 100 000 clustered rows and 22% less for a
  million SIFT vectors, at the default settings. That is now as fast as pgvector or faster on
  all three benchmark data sets. The index comes out the same, byte for byte, so there is
  nothing to gain from a `REINDEX`. A build uses more memory while it runs, about 120 MB for
  a million rows. [docs/BENCHMARKS.md](docs/BENCHMARKS.md#what-a-build-remembers) has the
  figures.

## [0.5.0] - 2026-12-28

Searches that find the right cluster, on the indexes you already have, and an index that
no longer depends on how it was built.

**Upgrading:** install the new package, then run `ALTER EXTENSION brindle UPDATE;` in
each database that uses it and reconnect. Existing indexes keep working and nothing in
this release needs a `REINDEX`. **If you tuned `brindle.ef_search` for filtered queries,
time them again:** they find more, and some take longer. Coming from 0.3.0 or earlier, also
look for queries with a `LIMIT` above `brindle.ef_search`, as described under
[0.4.0](#040---2026-12-26). Coming from 0.1.0 or 0.2.0 with a cosine index, do the check for
zero vectors under [0.2.1](#021---2026-12-25).

### Changed

- **Fewer searches miss everything.** On rows in separate clusters, a search sometimes
  ended in the wrong one and found nothing right. It now explores two ways down through
  the graph instead of one. **Existing indexes gain without a `REINDEX`.** On two indexes
  built by 0.4.0, recall at the default `ef_search` went from 97.7% to 98.7% and from
  98.6% to 99.9%. Filtered searches gain most: a 10% filter over 1000 clusters went from
  74% to 90%.
- **Some filtered searches take longer at the same `ef_search`,** mostly up to 15% and 41%
  in the worst case measured, and find more for it. Getting the same answers from 0.4.0
  took longer in ten of eleven cases. If yours were good enough already, lower `ef_search`.
  Unfiltered searches take 1 to 2% longer.
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md#two-ways-down-instead-of-one) has the figures.
- **A table gets the same index whatever `max_parallel_maintenance_workers` says.** At 0,
  or with parallelism off for the table or the server, 0.4.0 built a different index, and
  on rows in separate clusters one that found less: 97% of the right rows at the default
  `ef_search` against 99% on a generated benchmark. The setting now only decides how long
  a build takes. **If you built an index with 0.4.0 and helpers turned off, or with an
  earlier version, a `REINDEX` may find you more rows.** Existing indexes are otherwise
  untouched.
- **Build times moved a little.** On 100 000 generated rows, default builds of clustered
  data take 13% less time and one-thread builds of uniform data 16% less. A million SIFT
  vectors on one thread take 7% more. The others take about as long as before.
  [docs/BENCHMARKS.md](docs/BENCHMARKS.md#the-parallel-build) has the figures.

### Fixed

- **Searches are counted in `pg_stat_user_indexes.idx_scan`.** It stayed at 0 however busy
  a Brindle index was, so tools that look for unused indexes would suggest dropping it.
  Counting starts with this version.

## [0.4.0] - 2026-12-26

`IN` lists inside the index, parallel index builds, and no more answers cut short by the
choice of plan.

**Upgrading:** install the new package, then run `ALTER EXTENSION brindle UPDATE;` in
each database that uses it and reconnect. Existing indexes keep working and nothing in
this release needs a `REINDEX`. **Look first for queries whose `LIMIT` is above
`brindle.ef_search`, 64 by default:** they returned too few rows, and now read the whole
table until you raise that setting. Coming from 0.1.0 or 0.2.0 with a cosine index, also do
the check for zero vectors under [0.2.1](#021---2026-12-25).

### Added

- **`IN` lists are part of the search.** `tenant_id IN (1, 2, 3)` and `status = ANY ($1)`
  are now tested inside the index, on every type it can filter on. Until now they were
  applied to the rows the search had already picked, so a selective list could return far
  fewer rows than the `LIMIT` asked for. Existing indexes need no `REINDEX`.
  [docs/FILTERING.md](docs/FILTERING.md) § 3 has the details.

  The gain is largest for lists that match few rows. On 20 000 rows, one matching 5% went
  from finding 30% of the right rows to 95%. One matching 20% or more loses up to three
  points, as any filter that broad does.

### Changed

- **A query for more rows than `brindle.ef_search` is no longer cut short.** An index scan
  returns at most that many, 64 by default, so `LIMIT 100` could come back with 64 rows,
  and `LIMIT 10` with none if a filter on a column outside the index dropped them all.
  Postgres now reads the whole table when it expects that, and when there is no `LIMIT`:
  every row is there, but on a large table it is much slower. **To use the index, set
  `brindle.ef_search` to at least the `LIMIT`, and add the columns you filter on to the
  index.** This includes a filter Postgres can only guess about, such as one on a JSON
  field: index that expression too. Rows dropped by a join are still not allowed for.
- **Changing `brindle.ef_search` replans the session's prepared statements,** since the
  plan now depends on it. One prepared with its `LIMIT` as a parameter, and run several
  times above the old setting, may need preparing again to start using the index.
- **The planner knows what a search costs.** The price now grows with `ef_search` and with
  filters that match few rows. Small tables, and very selective filters with an ordinary
  index of their own, are more often answered without this index where that is faster.
- **`brindle_hybrid()` searches as deep as it is asked to.** Its vector side stopped at
  `ef_search` rows, so a `k` above 16 fused fewer candidates than intended.
- **`CREATE INDEX` and `REINDEX` use several cores.** With Postgres's default settings a
  build now takes about 40% of the time it did: a million SIFT vectors in 252 s instead of
  623 s. `max_parallel_maintenance_workers` says how many threads may help, never more
  than `max_parallel_workers` or the table's own `parallel_workers`; at 0 the build and
  its index are what they were. The first 1000 rows are always built one at a time.
- **An index built this way is a slightly different one**, the same for any number of
  helpers. Unfiltered searches found as much on SIFT1M and up to four points more on the
  generated benchmarks. One kind of filtered search got slower: 1% scattered matches at
  `ef_search` 256, by about a quarter. [docs/BENCHMARKS.md](docs/BENCHMARKS.md#the-parallel-build)
  has the figures. Existing indexes are untouched until a `REINDEX`.

## [0.3.0] - 2026-12-26

Filters on dates, timestamps, text, `uuid` and enums, and faster searches.

**Upgrading:** install the new package, then run `ALTER EXTENSION brindle UPDATE;` in
each database that uses it and reconnect. The new filters need that command; existing
indexes keep working and nothing in this release needs a `REINDEX`. Coming from 0.1.0
or 0.2.0 with a cosine index, also do the check for zero vectors under
[0.2.1](#021---2026-12-25).

### Added

- **Filters on dates, timestamps, text, `uuid` and enums.** `status = 'active'` and
  `created_at >= '2026-01-01'` can now be answered inside the index, by listing the
  columns after the vector: `USING brindle (embedding, status, created_at)`. Dates and
  timestamps support `=`, `<`, `<=`, `>` and `>=`; text, `varchar`, `uuid` and enums
  support `=`. Until now `CREATE INDEX` refused these types. It still refuses a text
  column with a nondeterministic collation, such as a case-insensitive one, and
  `citext`; the error says what to index instead.
  [docs/FILTERING.md](docs/FILTERING.md) § 3 says which comparisons stay outside the
  index.

### Changed

- **Searches read each row once instead of twice.** The distance and the check for a
  deleted row now come from the same page read. That is 7–16% fewer pages a query:
  4–10% off the median filtered search and about 2% off an unfiltered one at the
  default `ef_search`. Results are the same, and no index needs a rebuild.

## [0.2.1] - 2026-12-25

Two fixes for wrong or missing results. If you use a cosine index, check whether you
are affected by the first.

**Upgrading from 0.1.0 or 0.2.0:** install the new package, then run
`ALTER EXTENSION brindle UPDATE;` in each database that uses it and reconnect.
Then, for each cosine index, count the rows with an all-zero vector:

```sql
SELECT count(*) FROM items
WHERE brindle_vector_cosine_distance(embedding, embedding) = 'NaN';
```

If there are any, or there have been since the index was built, `REINDEX` it. For a
`real[]` column the function is `brindle_cosine_distance`. Nothing else needs a rebuild.

### Fixed

- **All-zero vectors no longer ruin a cosine index.** A zero vector, which is what a
  failed embedding call often leaves behind, has no direction and so no cosine
  distance to anything. Once a search had picked one up, no nearer row could take its
  place, both in queries and while the graph was built: with 1% of 5 000 rows zero,
  recall@10 fell from 1.000 to 0.199. They are now kept beside the graph, as rows with
  a `NULL` vector are. **`REINDEX` a cosine index whose table has, or has had, zero
  vectors.** Without it searches improve but do not recover: 0.909 in the same test,
  against 1.000 after a `REINDEX`. A query ordered by `<=>` through the index no
  longer returns zero vectors; a scan by filter alone still does. L2 and inner-product
  indexes were not affected.
- **L2 distance of very large and very small vectors.** The sum of squares was taken
  in single precision, so vectors more than about 1.8e19 apart were all infinitely
  far, and those less than about 1e-22 apart were at distance 0 or imprecise.
  `<->` and the `brindle_l2_distance` functions are now right whenever the distance
  itself fits a `real`, and an index returns such rows in that order. It still
  searches by the square, so among rows that far from the query it may not find the
  nearest.

## [0.2.0] - 2026-12-25

Faster builds, inserts and filtered search, and packages that load on every
PostgreSQL 16 and 17.

**Upgrading from 0.1.0:** install the new package, then run
`ALTER EXTENSION brindle UPDATE;` in each database that uses it and reconnect.
Existing indexes keep working. `REINDEX` one that has filterable columns to give it
the faster layout.

### Added

- **A benchmark on a public dataset.** `scripts/bench_ann.sh` measures recall
  against queries per second on SIFT1M, beside pgvector. At equal `ef_search` recall
  is the same to within half a point and Brindle's median latency is 13–18% higher.

### Changed

- **Filtered search no longer reads a row to test its attributes.** An index with
  attribute columns now keeps each neighbor's values in the neighbor list, which
  the search has just read. When matching rows are scattered through the table
  this halves latency (1% of 100 000 rows: 5.9 to 2.9 ms); when they lie together
  it saves about a tenth.
  This is on-disk format version 6. **Indexes built by 0.1.0 keep working
  without a rebuild**, and get the new layout from `REINDEX`; 0.1.0 cannot read
  an index built by this version. The price is a larger index, by about 288 bytes
  a row for each attribute column at the default `m`: 76 to 138 MB for 100 000 rows
  of 128 dimensions with two columns. Unfiltered queries on that same index are
  about a quarter slower. Create it `WITH (inline_attributes = off)` to
  keep the old layout. Above 13 columns at the default `m`, or fewer with a larger
  `m` × `gamma`, it is kept anyway.

- **Distances are 3–10× faster to compute at 128 dimensions and up.** The
  kernels added one component at a time, because the compiler may not reorder a
  floating-point sum written as a plain loop. They now keep 16 running sums side
  by side, which it can vectorize: at 768 dimensions L2 went from 638 to 75 ns,
  cosine from 670 to 153 ns and inner product from 633 to 51 ns. Below 16
  dimensions there is no gain. Index builds, searches and inserts all use them.
  The result is the same on every machine, but can differ from 0.1.0 in the last
  digits, so a rebuilt index may link a few rows differently. Existing indexes do
  not need rebuilding.

- **An insert into an existing index is about three times cheaper.** Choosing a
  new row's neighbors compares the same few vectors many times over, and each
  comparison went back to the index page: about 16 800 buffer visits a row at
  the default settings, now about 2 000. The graph an insert builds is
  unchanged.

### Fixed

- **The published benchmark figures were measured on the wrong server.** The
  Postgres that `cargo pgrx init` builds has assertions compiled in, which slowed
  every engine and pgvector more than Brindle: 0.1.0 was published as 13% slower
  than pgvector on an unfiltered query and was really about 40% slower. Recall was
  not affected. `scripts/bench_postgres.sh` now sets up a normal
  server, the benchmarks warn on any other, and `docs/BENCHMARKS.md` is measured
  again from scratch, with 0.1.0 beside the current code.

- **The packages load on every PostgreSQL 16 and 17 minor release.** The 0.1.0
  ones load only on 16.16, 17.12 and later, and only with glibc 2.38: anywhere
  else `CREATE EXTENSION` fails with an undefined symbol or a missing `GLIBC`
  version. They are now built against the oldest minor of each major, on Ubuntu
  22.04, so it and Debian 12 work too, and each one is loaded into the oldest and
  newest official images before it is published.

- **An inner product whose terms overflow single precision is no longer wrong
  when the true value fits.** Such a sum is redone in double precision, so for
  finite vectors `<#>` is never `NaN`, and is infinite only when the result
  itself is out of range.

## [0.1.0] - 2026-12-22

The first release: a PostgreSQL 16 and 17 extension for filter-aware, hybrid
vector search. What it provides:

- **The `brindle` index access method** — HNSW over `real[]` or
  `brindle_vector` columns, with L2 (`<->`), cosine (`<=>`) and inner-product
  (`<#>`) operator classes; `m`, `ef_construction` and `gamma` as index options
  and `brindle.ef_search` as a GUC; incremental `INSERT` and `VACUUM`.
- **`brindle_vector`**, a vector type that reads and writes pgvector's text
  format, so data moves over without pulling in another extension.
- **Filtered search**: `WHERE` predicates on indexed attribute columns are
  pushed into the graph traversal rather than applied afterwards.
- **Hybrid search**: `brindle_hybrid()` fuses a vector search with Postgres
  full-text search by Reciprocal Rank Fusion.
- **Durable storage**: the index lives in Postgres pages, read through the
  shared buffer cache and WAL-logged, so it survives a crash and reaches
  replicas.

Linux x86-64 packages for pg16 and pg17 are attached to the GitHub release.
Each tarball mirrors its `pg_config` install paths, so it extracts at `/` over a
PGDG-style install.

The entries below describe the larger changes made on the way to this release,
in the order they landed.

### Added

- **Hybrid search: `brindle_hybrid()`.** One set-returning function runs a
  Brindle vector search and a Postgres full-text search over the same table and
  fuses their *ranks* with Reciprocal Rank Fusion, so a row both signals agree on
  outranks a row only one of them ranks highly:

  ```sql
  SELECT * FROM brindle_hybrid('products', 'id', 'embedding', 'tsv',
                               'wireless headphones', $1::brindle_vector,
                               k => 5, config => 'english');
  ```

  It returns `(id, score, vector_rank, text_rank)`; a `NULL` rank means that
  side did not surface the row. The distance operator is read from the vector
  column's Brindle index rather than passed in, so the vector side always orders
  the way the index does. The text column may be a `tsvector` or plain text;
  the id column must be an integer type. Table and column names are quoted by
  Postgres and every value is a bound parameter.
- **A filtered + hybrid RAG walkthrough** in `examples/rag/`: a 16-row catalog
  with checked-in embeddings that runs in `psql` with no model download, API key
  or network, and shows the exact output of every query.

- **Filtered vector search from SQL.** A `WHERE` clause on an indexed attribute
  column is pushed into the graph traversal, so the search returns *k* rows that
  satisfy the predicate rather than *k* nearest rows that are then filtered down
  to fewer:

  ```sql
  CREATE INDEX ON docs USING brindle (embedding, tenant_id, price);
  SELECT id FROM docs
   WHERE tenant_id = 7 AND price < 50
   ORDER BY embedding <-> $1 LIMIT 10;
  ```

  Filterable columns are **key columns after the vector**, not `INCLUDE`
  columns: Postgres only matches a qual to a column in the search key, so a
  predicate on an `INCLUDE` column never reaches the index and the executor
  filters afterwards. Measured at 1% selectivity on 20 000 rows, pushdown
  returns the full 10 requested rows at recall 0.9 against an exact scan; the
  same query filtered afterwards comes up short, because `ef_search` bounds the
  candidates before the filter is applied.

  Equality and range comparisons (`=`, `<`, `<=`, `>`, `>=`) are pushed for
  `bool`, `int2`, `int4`, `int8`, `float4` and `float8` columns. Comparisons
  work across widths within a family — `bigint_col = 42` pushes without the
  literal needing a cast — because the integer types share one operator family
  and the float types another. Integers and floats do not mix, since the stored
  value and the bound have to compare as one type. A `NULL`
  attribute satisfies no comparison, as in SQL.

  A qual the planner never offers the index — a `<>`, an expression, an
  unsupported column type — stays with the executor as it always did. A scan key
  the index *does* receive and cannot express, such as one whose value turns out
  to be NULL at run time, is refused rather than dropped: the scan reports a
  recheck and the executor re-tests every row it returns.

  Float comparisons follow PostgreSQL's total order, in which `'NaN' = 'NaN'` is
  true and `NaN` sorts above every other value — so a row storing `NaN`, and a
  `NaN` bound, return what a sequential scan returns.

  Because the attributes are search keys, the planner may also choose this index
  for a plain `WHERE attr = v` with no `ORDER BY` at all. That now works — it
  reads every node and tests the predicate — but is priced so the planner
  reaches for it only when nothing else can serve.
- PostgreSQL extension scaffold (`CREATE EXTENSION brindle`), built with pgrx.
- Distance kernels — squared L2, cosine, and (negative) inner product — exposed
  to SQL as `brindle_l2_distance`, `brindle_cosine_distance`,
  `brindle_inner_product`, and `brindle_negative_inner_product` over `real[]`.
- Pure-Rust in-memory HNSW graph: construction, layered search, brute-force
  reference search, and soft-delete with compaction.
- The `brindle` index access method: `CREATE INDEX ... USING brindle (embedding)`
  builds an HNSW graph over a `real[]` column and stores it in the index
  relation.
- Nearest-neighbor index scans — `SELECT ... ORDER BY embedding <-> $1 LIMIT k`
  is answered from the index, nearest first, through the new `<->` L2 distance
  operator over `real[]` and the default `real_array_l2_ops` operator class.
  A scan runs one search at `brindle.ef_search` and returns its rows in distance
  order, so it yields **at most `ef_search` rows**: a `LIMIT` larger than the
  budget — or an `ORDER BY` with no `LIMIT` at all — comes back short, and
  raising `brindle.ef_search` is how you see further. The ceiling is what buys
  the ordering guarantee, since producing more rows means widening the search,
  and a wider graph search can turn up a row nearer than one already returned.
- Rows inserted after `CREATE INDEX` are picked up automatically — `INSERT` and
  `UPDATE` no longer error, and the new vectors are findable through an index
  scan without a `REINDEX`. Each insert rewrites the stored graph, so the cost
  is proportional to index size: bulk loads are still far faster as `COPY`
  followed by `CREATE INDEX`.
- `VACUUM` integration: entries for deleted rows are tombstoned so the index
  never returns a heap slot that has been recycled for a different row.
- Criterion micro-benchmarks for the distance kernels.
- CI: rustfmt, clippy, and pgrx integration tests on PostgreSQL 16 and 17.
- Repository hygiene: PR/issue templates, Dependabot (cargo + GitHub Actions),
  contributor guide.

- **A filtered-search benchmark against pgvector**, sweeping predicate
  selectivity for both an uncorrelated and a correlated label:
  `SHARED_BUFFERS=1GB SELECTIVITY=1 PGVECTOR=1 scripts/bench_index.sh`. Results,
  method and caveats in `docs/BENCHMARKS.md`, with the chart in the README.

  On 100 000 rows × 128 dimensions with a correlated filter at 1% selectivity,
  Brindle answers at recall@10 of 0.940 where pgvector's iterative scan reaches
  0.113, in about an eighth of the time (6.71 ms against 55.2 ms); given its
  best scan budget pgvector reaches 0.870 at 159 ms. The exact sequential scan
  -- perfect by definition -- takes 14.5 ms, about twice Brindle's latency.

  It does not win everywhere, and the write-up says where. With an
  *uncorrelated* filter pgvector's iterative scan matches or beats Brindle's
  recall in six of eight cells and is faster in all of them. Post-filtering is
  the cheapest arm at every tight point with the default beam while answering a
  different question at a recall near zero. pgvector's build is randomised, so
  its figures are reported as a range across rebuilds rather than as a number.

### Changed

- **Fixed: a selective filter could strand the search in one fragment of the
  matching rows — and `brindle.ef_search` stopped helping.** At around one row in
  twenty matching, the matching rows stop forming one connected graph: a matching
  row usually has one or two matching neighbours and they are often each other's.
  Traversal only bridged out of a row with *no* matching neighbour, so it
  explored one fragment and stopped, and because the frontier was empty rather
  than the budget spent, raising `ef_search` bought nothing. Measured on 10 000
  rows at 1% selectivity, recall@10 was 0.356 / 0.455 / 0.526 / 0.530 at
  `ef_search` 64 / 128 / 256 / 512 — a ceiling, not a curve.

  A search that ends with fewer than `ef_search` matching rows now goes back to
  the rows it walked past and bridges out of them, nearest first. Recall@10 on
  that fixture becomes 0.500 / 0.709 / 0.922 / 0.985, and on a 20 000-row
  128-dimensional index at 1% selectivity the old ceiling of 0.928 becomes 1.000.

  It costs nothing where it is not needed: a query whose result heap fills never
  reaches it — its counters and recall are identical to not having it — and a
  predicate nothing satisfies is unchanged. A filter *correlated* with vector
  position benefits too, at 1% selectivity going 0.872 → 0.905.

  Where it does fire it is not cheap, and the trade is the point. Whenever fewer
  rows match than `brindle.ef_search`, the heap cannot fill and the query spends
  its detour allowance in full: on 20 000 rows at 128 dimensions and 1%
  selectivity, `ef_search` 256 goes from 0.79 ms to 5.73 ms per query for recall
  0.933 → 0.997, and `ef_search` 1024 from 0.77 ms to 20.87 ms for 0.933 →
  1.000. That is recall which was previously unreachable at any setting. Lower
  `brindle.ef_search` if you would rather have the old cost than the extra
  recall.
- **Fixed: a float comparison could return the wrong rows.** The index ordered
  floats by IEEE 754, where `NaN` compares with nothing, while PostgreSQL gives
  floats a total order in which `'NaN' = 'NaN'` holds and `NaN` sorts above
  everything. A row storing `NaN` was therefore dropped from a comparison SQL
  would satisfy: on 400 rows plus two storing `NaN`, `WHERE score >= 1` returned
  398 rows by sequential scan and 396 through the index.

  This was documented as costing rows and never wrong ones, which does not
  survive negation — under `NOT EXISTS` the dropped rows came back as *extra*
  ones, 4 by sequential scan against 6 through the index. Float comparisons now
  follow PostgreSQL's rule, so both agree. A `NaN` bound is no longer refused at
  the boundary either, since it is now answerable.
- **A filter that correlates with vector position is now answered.** When the
  matching rows sit *away* from the query — a tenant whose documents cluster, a
  price band, a date range — the search previously could not reach them at all:
  on a 10 000-row fixture whose filter selects regions 46 units from the query,
  `WHERE price < 5 ORDER BY embedding <-> $1 LIMIT 10` returned **zero rows** at
  every `brindle.ef_search` below 5000, while an uncorrelated filter of the same
  5% selectivity returned all ten. Raising `gamma` did not help.

  The layer descent now probes each layer above 0 for a node that matches the
  predicate and hands one down, so the bottom layer starts inside the matching
  region rather than tens of hops away. The same query returns 10 of 10 rows at
  the default `ef_search`, at recall 1.00 against an exact scan (0.90 at 1%
  selectivity). Navigation itself is unchanged, and an unfiltered search is
  unaffected in both results and cost.

  Uncorrelated filters — the case that already worked — are unchanged in recall
  and cost roughly 10% more per query in vector distances. See
  `docs/FILTERING.md` § 2(c).
- **The filtered walk now has a cost ceiling that does not grow with the index.**
  A tombstoned row still satisfies a predicate, so a graph whose matching rows
  have all been deleted gave the traversal nothing to stop on and it walked the
  whole index — 156 ms at 100 000 rows. Filtered traversal is now bounded by a
  total expansion allowance (16 × `ef_search`) as well as by the existing detour
  allowance, which holds that case flat: measured 206 → 2007 node expansions
  from n = 2000 to n = 20 000 before, and 235 → 1036 (the ceiling) after.

  The ceiling covers the predicate-aware part of a query and not the whole of it.
  Unfiltered search has the same missing stop condition and still has it, and a
  filtered query's layer descent navigates unfiltered — so a table with *every*
  row tombstoned, rather than merely every matching one, still costs work
  proportional to the index (2353 node expansions at n = 20 000 against a 1024
  allowance). Closing that is a decision about plain HNSW recall rather than
  about filtering.
- **Fixed: an index scan could return fewer rows than a sequential scan of the
  same query.** A row whose indexed vector is `NULL` cannot go in the graph —
  there is nothing to place or to rank — and was skipped outright. But the index
  is not registered as partial, so PostgreSQL believes it covers every row in the
  table, and a plan that used it silently came back short: on 400 rows plus three
  with a `NULL` embedding, `SELECT count(*) ... WHERE bucket = 7` returned 43 by
  sequential scan and 40 through the index. That is a wrong answer rather than a
  recall trade.

  Those rows are now stored beside the graph with their attribute values, and a
  scan that returns every matching row consults them, applying the predicate
  exactly as it does to a row in the graph. `INSERT`, `VACUUM` and rollback treat
  them like any other indexed row.

  **A ranked scan still omits them, by design.** A `NULL` vector has no distance,
  so it has no place in an `ORDER BY embedding <-> $1` result; an ordered scan is
  already bounded by `brindle.ef_search` and documented as returning at most that
  many rows. Leaving unrankable rows out of a ranking is consistent with that.
  The unordered path is different in kind: its whole purpose is to return every
  matching row.

- **The index is now stored in Postgres pages and updated in place. The on-disk
  format is version 4: an index built by an earlier build must be rebuilt with
  `REINDEX`,** and reading one reports the format it was written in and names
  `REINDEX` rather than misreading it. No released version wrote an older format.

  The graph lives in the index relation as ordinary pages — a metapage, one
  element tuple per row holding its heap pointer, attribute values and vector,
  and one neighbor list per node per layer — laid out as
  [`docs/STORAGE.md`](docs/STORAGE.md) specifies. What changes for a user:

  - **Scans read pages through the shared buffer cache.** Nothing is decoded or
    held per backend, so there is no cold first query and no per-connection copy
    of the index; a server with many connections holds the index once.
    `brindle.cache_max_mb` is gone with the cache it bounded.
  - **An `INSERT` adds its row in place**: O(m · log n) page reads and a handful
    of page writes, each its own WAL record, instead of rewriting the stored
    graph. A single-row `INSERT` no longer costs O(index) in CPU or WAL.
  - **Inserts reach the index immediately**, as in any Postgres index. There is
    no longer a per-transaction staging buffer, write-back, or `ExecutorStart`
    hook, so none of their caveats apply: a parallel worker, another session and
    the inserting transaction all read the same pages. A rolled-back insert
    leaves an entry pointing at a dead heap tuple; heap visibility keeps it from
    being returned and `VACUUM` tombstones it, the ordinary index behavior.
  - **`VACUUM` tombstones in place** — one flag per dead row, one WAL record per
    page that changed — rather than rewriting the index.
  - **Crash safety is per change.** Each page change is WAL-logged on its own,
    in an order that leaves a valid, queryable index after a crash at any point;
    the worst case is a node with fewer edges than intended.
  - Filterable attribute values are stored with each row, and rows with no
    vector are kept on the index's own pages, so both survive a restart.

  Two limits come with every row and neighbor list fitting one page, the same
  trade pgvector makes: **at most 2000 dimensions can be indexed** (fewer with
  attribute columns — each takes 16 bytes, so eight cost 32 dimensions;
  `CREATE INDEX` and `INSERT` refuse a wider vector with an error naming its
  width and the limit, whatever level the row would have drawn), and
  **`2 · m · gamma` may be at most 1024**, down from 2048.
- **Fixed: cosine distance was wrong for very large and very small vectors.**
  It multiplied the two squared lengths in single precision, which overflows for
  components above about 4e8 and loses precision below about 1e-11 at 128
  dimensions; further out the squared lengths themselves overflow or vanish. A
  128-dimensional vector compared with itself, distance 0 at any length, came out
  as 1 with every component at 1e9, 0.013 at 1e-12, and `NaN` at 1e19 or 1e-19.
  `<=>`, `brindle_cosine_distance` and cosine indexes all computed it this way.

  Nothing overflows or underflows now for any finite component value, and a
  zero vector still gives `NaN`. Rounding also no longer takes the result
  slightly below 0 or above 2: as in pgvector, the similarity is clamped to
  [-1, 1]. Before, a vector against a scaled copy of itself could come out
  negative — eight 1s against eight 0.1s gave −1.2e-7 — which breaks
  `sqrt(2 * (a <=> b))`.

  An ordinary vector costs about 5% more per distance at 128 dimensions and
  about 1% at 768 and 1536, and a zero vector about 13% more. Only vectors near
  those extremes take a slower path, at about twice the cost.

- **Filtered search reads each attribute row and neighbor list once per
  search.** On paged storage every predicate check and neighbor-list read is a
  buffer visit, and the filtered traversal repeated them: it tested the
  predicate on a neighbor before checking whether it had already seen it, kept
  no verdict, and re-read a bridge node's neighbor list from every expansion
  that reached it. A typical 1% correlated query touched 233 419 shared buffers,
  and the median one took 52.4 ms, slower than an exact scan. Each search now
  keeps the verdicts and lists it has read: the same query touches 11 924
  buffers, the median is 6.71 ms, and every query returns exactly the rows it
  did before. Unfiltered scans also stop reading attribute rows they never
  needed.

### Known limitations

- **Filtered queries are slower than on the interim in-memory format.** At 1%
  correlated selectivity a query takes about 6.7 ms where the in-memory format
  took about 3.2 ms; at `ef_search` 256 it is slower than an exact scan, and
  under an uncorrelated filter pgvector's iterative scan is faster. Under that
  filter most of the remaining cost is reading each candidate's attribute row
  from its element page; `docs/BENCHMARKS.md` has the figures.
- Inserts into an existing index cost about 6 ms a row at 32 dimensions whatever
  the index size, and no longer get cheaper when batched in one transaction.
- A scan returns at most `brindle.ef_search` rows, so a larger `LIMIT` — or an
  `ORDER BY` with none — comes back short. Raise the setting to see further. The
  ceiling is what makes the ordering guarantee hold.
- Writes to one index are serialized: concurrent `INSERT`s into the same
  indexed table queue behind each other for the length of each row's insert.
  Reads are never blocked. A bulk load is still far faster as `COPY` followed by
  `CREATE INDEX` than as inserts into an existing index.
- `VACUUM` tombstones deleted rows but does not reclaim their space, so an index
  under heavy churn grows until it is rebuilt with `REINDEX`.
- Quantization is not in the index: RaBitQ 1-bit codes with exact re-rank are
  implemented and tested in the `brindle-core` crate, but the index stores every
  vector at full `float4` width.
- `brindle_hybrid()` needs a `brindle_vector` column with a Brindle index on it;
  a `real[]` column can be indexed and searched with `ORDER BY`, but not used by
  `brindle_hybrid()`.
- At most 2000 dimensions can be indexed, fewer with attribute columns (see the
  storage entry above).
