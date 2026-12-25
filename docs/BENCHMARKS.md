# Brindle — Performance Baseline

Honest numbers for the index: how long it takes to build, how long a query
takes, how much of the true answer it finds, and what an insert costs, against
pgvector on the same rows.

Read the caveats before quoting anything here. Two of the numbers below say
more about the fixture than about Brindle, and one of them looks alarming until
you know why.

> **The figures published with 0.1.0 were wrong, and this file replaces them.**
> They came from the Postgres that `cargo pgrx init` builds, which has assertions
> compiled in and fills every allocation with random bytes. That is right for
> tests. For timing it is not: it slowed every engine, and pgvector more than
> Brindle, so it hid part of Brindle's gap. 0.1.0 was published as 13% slower than
> pgvector on an unfiltered query. On a normal server it was about 40% slower.
> Everything here was measured on a normal server. Recall does not depend on the
> server and is unchanged on the clustered and filtered fixtures; the uniform
> fixture's vectors do depend on it, so its figures have moved
> ([why](#uniform-fixture--the-worst-case-and-a-lesson)).

## How to reproduce

```bash
scripts/bench_postgres.sh                 # once: a Postgres without assertions, and pgvector
export BENCH_PGRX_HOME=~/.pgrx-bench SHARED_BUFFERS=1GB
SHAPE=clustered PGVECTOR=1 scripts/bench_index.sh   # clustered + comparison
PGVECTOR=1 scripts/bench_index.sh                   # uniform + comparison
```

**Every results table in this file comes from those two runs or from one of the
two other commands given below**, for insert cost and for filtered search. What
does not is marked where it appears: figures for 0.1.0, ranges across several
runs, and a few one-off measurements that no command here reproduces.

The scripts warn when the server has assertions on, and every run's header says
which it was. Each command builds the extension in release mode, starts Postgres,
generates the data and prints the tables below. Knobs (`ROWS`, `DIMS`, `QUERIES`,
`K`, `SHAPE`, `PG`, `SHARED_BUFFERS`) are documented at the top of the script.

Figures are only comparable within a set of runs made together. Latency moves a
few percent between sessions, and far more when something else is using the
machine: runs made while it was busy came out between 5% and 80% slower, and were
thrown away. These were made overnight with 0.1.0 and the current code
alternating, on eight cores of which one was busy with something else throughout.

Nothing here runs in CI. Timing on a shared runner is noise, and no number in
this file should ever gate a merge.

## What was measured

| | |
|---|---|
| Commit | `c972586` on `main`, plus the benchmark scripts' own changes, which the build does not read |
| Machine | Intel i7-9700K @ 3.6 GHz, 8 cores, 15 GB RAM, WSL2 (kernel 6.18) |
| PostgreSQL | 17.10, built by `scripts/bench_postgres.sh`: `-O2`, no assertions. Default `postgresql.conf` except `shared_buffers = 1GB` (below) |
| pgvector | 0.8.0, its default build flags |
| Build | `cargo build --release`, no `target-cpu` flag (baseline x86-64) |
| Dataset | 100 000 rows × 128 dimensions |
| Queries | 100 query vectors per `ef_search` point, k = 10 |
| Index params | defaults: `m = 16`, `ef_construction = 64` |

**Why `shared_buffers` is raised.** Both indexes are read through the shared
buffer cache, and Postgres's default 128 MB cannot hold the filtered run's two
indexes (79 MB and 138 MB) together with the heap. The filtered sweep alternates
the engines query by query, so at the default they evict each other's pages. 1 GB
holds everything, which is how anyone running either extension would size the
server, and it treats the engines alike.

The `ef_search` sweep starts at 16 rather than 10 on purpose: a scan returns at
most `ef_search` rows, so a sweep point below `k` would measure that ceiling
instead of the graph. The one point below `k` — `ef_search = 1` — is a latency
control that deliberately reports no recall, because a scan returning one row
has recall@10 ≤ 0.100 by construction.

### Since these runs

A scan used to read each candidate's page once for its distance and again to see
whether it was deleted. It now reads it once. The tables here were not remade for
that, except the SIFT1M speeds. Its effect was measured on its own, by swapping the
two builds of the library over the same indexes, twelve passes in alternating order,
each query counting at its median:

| Search, at `ef_search` 64 | pages read | p50 before | p50 after |
|---|---|---|---|
| SIFT1M, unfiltered | −11.5% | 1.58 ms | 1.54 ms (−2%) |
| 100 000 rows, unfiltered | −16% | 0.81 ms | 0.80 ms (−2%) |
| 100 000 rows, 1% filter, correlated | −12% | 5.80 ms | 5.52 ms (−5%) |
| 100 000 rows, 10% filter, correlated | −13% | 3.49 ms | 3.36 ms (−4%) |
| 100 000 rows, 1% filter, uncorrelated | −7% | 2.99 ms | 2.81 ms (−6%) |
| 100 000 rows, 10% filter, uncorrelated | −12% | 0.81 ms | 0.73 ms (−10%) |

Every query returned the same rows from both. pgvector, timed alongside on SIFT1M as
a control, moved by 0.5% at that setting, so a difference of a percent or so is noise.
The 100 000-row index in this comparison has two attribute columns even for the
unfiltered row.

## Results

### Clustered fixture — the one worth comparing against later

100 centroids with local noise, which is roughly how real embeddings sit:
locally dense, globally separated.

| `ef_search` | p50 | p95 | recall@10 |
|---|---|---|---|
| 1 (control) | 0.12 ms | 0.17 ms | — |
| 16 | 0.26 ms | 0.34 ms | 0.814 |
| 32 | 0.34 ms | 0.49 ms | 0.932 |
| 64 | 0.46 ms | 0.58 ms | 0.966 |
| 128 | 0.61 ms | 0.75 ms | 0.974 |
| 256 | 0.86 ms | 1.09 ms | 0.974 |

Build: **32.7 s**, single-threaded. Index: **73 MB** (heap: 56 MB).

Every query reads the index through the shared buffer cache. The table is warm in
the ordinary Postgres sense: the index fits in `shared_buffers` and the sweep runs
after a warm-up. A query after a server restart, before the pages are cached,
would cost more. That cold case is not measured here.

Recall reproduces to three decimals on every run: the build takes a fixed RNG
seed. Latency moves a few percent between runs, which is why it is quoted to two
decimals and no further, and why the search-cost table below is measured as a
paired difference rather than read off this one.

### Uniform fixture — the worst case, and a lesson

Every component independent and uniform.

| `ef_search` | p50 | p95 | recall@10 |
|---|---|---|---|
| 1 (control) | 0.14 ms | 0.20 ms | — |
| 16 | 0.45 ms | 0.60 ms | 0.131 |
| 32 | 0.69 ms | 0.99 ms | 0.224 |
| 64 | 1.15 ms | 1.46 ms | 0.332 |
| 128 | 2.12 ms | 2.74 ms | 0.482 |
| 256 | 3.95 ms | 4.91 ms | 0.643 |

Build: **76.4 s**. Index: **73 MB**.

Recall of 0.15 looks like a broken index. It isn't. In 128 uniform dimensions
distances concentrate: the benchmark measures it directly, and the 1000th
nearest neighbour sits at **1.139×** the distance of the 1st (0.961 → 1.332 on
the clustered fixture, a ratio of **1.386**). A greedy graph walk has almost no
gradient to follow, so no amount of `ef_search` rescues it — and the pgvector
control below scores the same on the same data.

This is the number to hold onto when reading anyone's ANN benchmark, including
this one: **recall is a property of the dataset at least as much as of the
index.** Realistic recall against public datasets with published ground truth
is measured [further down](#on-a-public-dataset-sift1m).

This fixture's vectors depend on the server, not only on the seed: they are
generated inside a hash aggregate that spills, and what spills depends on how much
memory each allocation takes. The figures published with 0.1.0 (0.375 at
`ef_search` 64) describe different vectors. 0.1.0 on these ones scores 0.349. One
fixture cannot tell the versions apart, because a change in the last digit of a
distance sends the build down another path, so they were also compared outside
Postgres over 24 sets of 100 000 uniform vectors: their mean recall agrees to
within 0.002 at `ef_search` 16, 64 and 256. The clustered fixture is not generated that way and is
the same everywhere.

## What changed since 0.1.0

The released 0.1.0 and the current code, on the same server, the same night, runs
alternating. Clustered fixture:

| | 0.1.0 | now |
|---|---|---|
| index build | 109.3 s | **32.7 s** |
| query p50, `ef_search` 64 | 0.54 ms | **0.46 ms** |
| 1% filter, matches scattered, `ef_search` 64 | 7.03 ms | **3.14 ms** |
| 1% filter, matches scattered, `ef_search` 256 | 22.0 ms | **9.10 ms** |
| 1% filter, matches in one region, `ef_search` 64 | 6.54 ms | **5.67 ms** |
| insert, one row per statement (32-d, 20 000 rows) | 3.72 ms | **1.07 ms** |
| insert, 100 rows in one statement (32-d, 20 000 rows) | 2.88 ms | **0.47 ms** |
| index size, no attribute columns | 73 MB | 73 MB |
| index size, two attribute columns | **76 MB** | 138 MB |
| recall@10, every clustered and filtered point | the same | the same |

Three changes account for it:

- **The distance kernels are vectorized.** They used to add one component at a
  time, because the compiler may not reorder a plain floating-point sum. They now
  keep 16 running sums side by side. That is most of the build and part of
  everything else.
- **An insert reads each vector once.** Choosing neighbours compares the same few
  vectors many times over, and each comparison went back to the page: about 16 800
  buffer visits a row, now about 2 000 (`EXPLAIN (ANALYZE, BUFFERS)`, one-off).
- **Attribute values are kept in the neighbour lists.** Testing a filter used to
  read each candidate's own page. This is what doubles the speed of scattered
  filters, and also what enlarges the index. It costs unfiltered queries on that
  same index about a quarter (0.55 ms against 0.69 ms, a one-off comparison of the
  same index built both ways). `WITH (inline_attributes = off)` turns it off; an index built by 0.1.0
  keeps the old layout until it is rebuilt.

## What the search itself costs

Total latency is a blunt instrument for this. The clustered sweep spans about a
millisecond of p50, and run-to-run drift is a few percent, so differences
between adjacent rows of the tables above are partly noise.

The measurement that works pairs each query against **its own** timing at
`ef_search = 1`, so the fixed per-scan cost cancels, and interleaves the sweep
points inside the query loop so no point gets a colder cache than another. A
warm-up of five real queries runs first; the plan guard uses `EXPLAIN` without
`ANALYZE` and therefore executes nothing.

Median extra milliseconds over that same query's `ef_search = 1`:

| `ef_search` | clustered | uniform |
|---|---|---|
| 16 | +0.14 ms | +0.30 ms |
| 32 | +0.22 ms | +0.54 ms |
| 64 | +0.33 ms | +0.99 ms |
| 128 | +0.48 ms | +1.96 ms |
| 256 | +0.74 ms | +3.80 ms |

**Read these as a scale from one run, not as calibrated per-point values.**

Two things are robust. **Search is most of a query**: at `ef_search = 256` it is
0.74 of 0.86 ms clustered and 3.80 of 3.95 ms uniform. And **on the uniform
fixture the cost roughly doubles as the budget doubles**, because in 128 uniform
dimensions the walk has no gradient to converge on and spends everything it is
given, and still reaches only 0.643 recall.

It would be tidy to say the clustered walk converges early and leaves its
budget unused, and the recall column forbids it: recall climbs 0.814 → 0.966
between `ef_search` 16 and 64, so the search is plainly finding more in that
range. Convergence is a fair description only from 128 to 256, where recall
stops moving.

**The tail is tight.** The p95 of the same paired deltas is +0.21 to +0.93 ms
clustered, at most about 1.5× the median at any point.

## What an insert costs

Its own run set, at 32 dimensions:

```bash
# DIMS=32 because that is what the table below reports; the driver's default is
# 128, and the sweep knobs keep it from running the full 100k baseline first.
INSERTS=1 DIMS=32 ROWS=2000 QUERIES=5 scripts/bench_index.sh
```

| rows in index | one row per statement | 100 rows in one statement |
|---|---|---|
| 2 000 | 1.14 ms | 0.46 ms |
| 8 000 | 1.31 ms | 0.48 ms |
| 20 000 | 1.07 ms | 0.47 ms |

Milliseconds per row. **The cost does not depend on the size of the index**: across
a tenfold growth neither column rises. A single-row statement costs more because it
is a transaction of its own, and waits for its commit to reach disk.

A row still costs about three times what an in-memory build spends on it (the same
run's 2 000-row build took 296 ms, about 0.15 ms a row), and writers to one index
queue behind each other. So a bulk load is still faster as `COPY` followed by
`CREATE INDEX` than as inserts into an existing index.

## Comparison with pgvector

pgvector 0.8.0, built against the same PostgreSQL, indexing **the same rows**,
answering **the same queries**, scored against **the same ground truth**, at
matched `m = 16` and `ef_construction = 64`. Both indexes are read through the
shared buffer cache.

### Clustered fixture

Both sides warmed and interleaved the same way. That matters: an earlier draft
measured pgvector with the block sweep this file calls invalid on the Brindle
side, which makes a comparison partly a comparison of protocols.

| `ef_search` | Brindle p50 | pgvector p50 | Brindle recall | pgvector recall |
|---|---|---|---|---|
| 16 | **0.26 ms** | 0.28 ms | 0.814 | 0.820 |
| 32 | 0.34 ms | **0.32 ms** | 0.932 | 0.938 |
| 64 | 0.46 ms | **0.38 ms** | 0.966 | 0.974 |
| 128 | 0.61 ms | **0.48 ms** | 0.974 | 0.981 |
| 256 | 0.86 ms | **0.63 ms** | 0.974 | 0.981 |

| | Brindle | pgvector |
|---|---|---|
| build, parallel (as shipped) | — | **9.7 s** |
| build, `max_parallel_maintenance_workers = 0` | 32.7 s | **22.1 s** |
| index size | **73 MB** | 79 MB |

**Latency: level at a small beam, behind as it grows.** Brindle is slightly ahead at
`ef_search = 16` and slower from 32 up: by 21% at 64 and 37% at 256. The gap widens
with the beam, so it is in the per-node work and not in a fixed cost. The obvious
candidates are listed under the asymmetries below.

**How large the gap is depends on how it is measured.** The table times each engine
in a run of its own. With the two taking turns query by query, as the
[SIFT1M comparison](#on-a-public-dataset-sift1m) does, Brindle took 4–7% longer at
16, 8–11% at 64 and 11–14% at 256, in three repeats on these same indexes. Whether
the query is planned each time or its plan reused makes no difference to that:
planning costs either engine 0.03 to 0.04 ms.

**Build: about 1.5× slower**, single-threaded against single-threaded. pgvector
builds in parallel by default and Brindle cannot, so what a user sees is 32.7 s
against 9.7 s. (The serial setting was verified to take effect rather than
assumed: the build shows zero parallel workers in `pg_stat_activity` where the
default run shows two.)

**Index size: Brindle's is about 8% smaller.**

**Recall: within a point of each other**, with pgvector ahead in this run. Read the
next section before quoting that either way.

### Why the pgvector recall figures are one sample and Brindle's are not

Brindle's build takes a fixed RNG seed, and its recall is identical to three
decimals across every run of this benchmark. pgvector's build is randomised, and
its recall moves between builds. Across all seven clustered builds measured on
this server:

| `ef_search` | Brindle (every run) | pgvector (7 builds) |
|---|---|---|
| 16 | 0.814 | 0.804 – 0.831 |
| 32 | 0.932 | 0.915 – 0.946 |
| 64 | **0.966** | **0.960 – 0.980** |
| 128 | 0.974 | 0.966 – 0.987 |
| 256 | 0.974 | 0.966 – 0.987 |

**Those are observed minima and maxima over a sample, not bounds.** So the recall
gap at `ef_search = 64` runs **from Brindle 0.006 ahead to 0.014 behind**, depending
on which pgvector build you draw, and any single-run figure for pgvector,
including the 0.974 in the table above, is one sample rather than the value.

### The control that makes the fixture point

Both implementations, same uniform fixture, same queries, same ground truth:

| `ef_search` | Brindle | pgvector |
|---|---|---|
| 16 | 0.131 | 0.142 |
| 32 | 0.224 | 0.209 |
| 64 | 0.332 | 0.331 |
| 128 | 0.482 | 0.489 |
| 256 | 0.643 | 0.660 |

A mature implementation scores within about two points of Brindle at every
point on uniform 128-dimensional data. That is the strongest available evidence
that the number measures the dataset and not the index, and it is why the recall
figures in this file should never be quoted without the fixture they came from.
Latency follows the same pattern as the clustered fixture: 1.15 ms against 0.95 ms
at `ef_search = 64`.

Both sides also build more than twice as slowly on this fixture (Brindle 76.4 s
against 32.7 s; pgvector 56.8 s serial against 22.1 s): structure makes neighbour
selection converge faster, for both implementations.

### Ways this comparison is still not apples to apples

Recorded because a comparison whose asymmetries are hidden is worse than none.

- **SIMD.** pgvector's Makefile compiles with `-march=native`, so its distance
  kernels use whatever this processor has, here 256-bit AVX2 and fused
  multiply-add. Brindle is a plain `cargo build --release` at baseline x86-64, so
  its kernels use 128-bit SSE2. A prototype AVX2 version of Brindle's took about
  two thirds of the time. This is one of the two obvious candidates for the latency
  gap above.
- **Page validation.** Brindle checks every item it reads off a page (bounds,
  lengths, block numbers) so a damaged index raises an error instead of reading
  garbage. How much of that pgvector does has not been compared. It is the other
  candidate, and a deliberate cost.
- **`maintenance_work_mem`.** pgvector builds inside it and warned it had spilled
  at the default, so its builds here were given 2 GB. That affects graph quality,
  not just build speed, so it moves the recall column too. Brindle ignores the
  setting entirely and builds its graph in backend memory — a defect on
  Brindle's side, not an advantage.
- **Harness overhead.** The plpgsql timing loop has a floor of about 0.016 ms,
  measured separately (it is a property of the harness,
  not the index). That is roughly 4% of either engine's figure at `ef_search` 64. It cancels entirely from the paired search-cost table.
- **Warm cache throughout.** Both sides, with `shared_buffers` large enough to
  hold both indexes. A comparison after a restart, or with an index larger than
  memory, would say more about storage and is not in this file.

## On a public dataset: SIFT1M

Everything above uses generated vectors. This is the standard comparison instead:
[SIFT1M](http://corpus-texmex.irisa.fr), one million 128-dimensional image
descriptors, 10 000 queries, and each query's exact neighbours as its authors
published them.

```bash
BENCH_PGRX_HOME=~/.pgrx-bench scripts/bench_ann.sh   # about 35 minutes, under 8 GB
```

![recall against queries per second on SIFT1M](assets/sift1m.svg)

| `ef_search` | Brindle recall@10 | pgvector recall@10 | Brindle QPS | pgvector QPS | Brindle p50 | pgvector p50 |
|---|---|---|---|---|---|---|
| 16 | 0.825 | 0.829 | 1,756 | **2,004** | 0.56 ms | **0.50 ms** |
| 32 | 0.914 | 0.916 | 1,145 | **1,273** | 0.88 ms | **0.79 ms** |
| 64 | 0.965 | 0.967 | 686 | **764** | 1.49 ms | **1.34 ms** |
| 128 | 0.989 | 0.989 | 384 | **425** | 2.70 ms | **2.44 ms** |
| 256 | 0.997 | 0.997 | 214 | **238** | 4.80 ms | **4.32 ms** |
| 512 | 0.999 | 0.999 | 123 | **134** | 8.38 ms | **7.66 ms** |

| | Brindle | pgvector |
|---|---|---|
| build, single-threaded | 658 s | **531 s** |
| build, two parallel workers | — | **223 s** |
| index size | **726 MB** | 782 MB |

**The same recall, about 11% slower.** At equal `ef_search` the two are within half
a point of recall of each other everywhere, and Brindle's median latency is 9–12%
higher at all eleven points measured. This is the job pgvector is built for, and
Brindle's design does nothing extra for it. How much of the gap comes from that
design is not known: pgvector is also compiled for this processor and Brindle is
not ([the asymmetries](#ways-this-comparison-is-still-not-apples-to-apples) apply
here too).

How it was measured:

- **The speeds are newer than the rest of this file**: 0.2.1 plus the change that
  reads each row once ([above](#since-these-runs)). The indexes, build times and
  recall are from the first run, which put the latency gap at 13–18%. That change
  explains only two or three points of the difference; both engines were also a
  little slower in the later session, pgvector by more.
- **Recall** is over all 10 000 queries. A returned row counts as right when it is
  as near as the true tenth neighbour, not when its id is in the published list:
  SIFT's vectors hold small integers and tie often. That is the ann-benchmarks rule.
- **Speed** is one connection running 500 of the queries, the engines taking turns
  query by query, with plans reused. Each query is timed in five passes about
  half a minute apart and counts at its median, because the machine was in light
  use at the time.
  Queries per second is one second over the mean of those.
- `shared_buffers` was 3 GB, enough for both indexes and both tables, and
  `maintenance_work_mem` 2 GB, which pgvector's build did not outgrow.

Not measured: more than one connection, other build parameters, and Brindle's
quantized codes, which the index does not use yet.

## Filtered search across selectivity — the differentiator

Everything above is *unfiltered* search, where Brindle has no reason to be
different. This section is the one the project exists for: `ORDER BY embedding
<-> $1 WHERE <predicate>`, as the predicate tightens.

```bash
SHARED_BUFFERS=1GB SELECTIVITY=1 PGVECTOR=1 SHAPE=clustered ROWS=100000 DIMS=128 QUERIES=30 \
  scripts/bench_index.sh
```

Three ways to answer it, on the same 100 000 rows, the same query vectors, the
same ground truth, and matched `m = 16` / `ef_construction = 64`:

| | |
|---|---|
| **brindle** | the predicate is pushed into the traversal, so the search budget is spent only on rows that can be answers |
| **pgv_post** | pgvector returns its `hnsw.ef_search` nearest rows and the executor filters afterwards — the naive approach |
| **pgv_iter** | pgvector 0.8's iterative scan: keep pulling candidates until enough pass the filter. Smarter, but traversal is still blind to the predicate |

### Two label shapes, and that is the whole point

Both labels are `ntile(100)`, so `bucket <= t` selects **exactly** t% of rows
either way — identical marginal distributions. They differ in one variable:

- **uncorrelated** — `ntile` over a hash of the id. Matching rows are sprinkled
  through every neighbourhood. *This is what every earlier recall test in this
  repository used.*
- **correlated** — `ntile` over distance from a fixed reference point, so
  matching rows form a **region** of the vector space.

Real predicates are usually the second kind: category correlates with content,
price with product type, tenant with topic. Measuring only the first is how this
project shipped a filtered search that returned *zero rows* on a correlated
predicate, and kept a full test suite green while doing it.

### Correlated predicate

Recall@10 and median latency, at both `ef_search` points measured. Both are
shown because publishing only the default hides where Brindle costs more — and
because a single-`ef` presentation is exactly what let a dead `ef_search` knob go
unnoticed for four tasks (`docs/FILTERING.md` § 2(d)).

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | **0.940** / 1.03 ms | 0.830 / **0.64** | 0.690 / 0.81 | 1.000 / 25.5 |
| 50% | 256 | **0.963** / 1.60 | 0.840 / **0.83** | 0.757 / 1.01 | " |
| 10% | 64 | **0.770** / 3.54 | 0.637 / 4.59 | 0.170 / **0.85** | 1.000 / 15.8 |
| 10% | 256 | **0.877** / 8.68 | 0.687 / 4.45 | 0.200 / **1.36** | " |
| 5% | 64 | **0.693** / 3.86 | 0.593 / 5.06 | 0.113 / **0.86** | 1.000 / 14.3 |
| 5% | 256 | **0.840** / 9.59 | 0.627 / 5.59 | 0.143 / **1.37** | " |
| 1% | 64 | **0.940** / 5.67 | 0.090 / 47.6 | 0.030 / **0.87** | 1.000 / 13.2 |
| 1% | 256 | **0.957** / 15.6 | 0.093 / 47.5 | 0.033 / **1.41** | " |

`exact` is a sequential scan with the index disabled; it has no `ef_search`, so
one figure covers both rows.

**Recall is what nobody else reaches, and at the default beam it is the faster
index too.** At 1% selectivity Brindle answers at 0.940<!--local,1,64,brindle,recall--> recall in 5.67<!--local,1,64,brindle,ms--> ms.
pgvector's iterative scan reaches 0.090<!--local,1,64,pgv_iter,recall--> in 47.6<!--local,1,64,pgv_iter,ms--> ms: Brindle finds about ten
times as many of the true rows in about an eighth of the time. The exact scan,
always correct, takes 13.2<!--local,1,-,exact,ms--> ms, more than twice Brindle's latency for the last six
points of recall. At 10% and 5% the picture is the same: Brindle is ahead of
iterative scan on recall and on latency, and faster than the exact scan.

**At 50% iterative scan is faster.** Brindle answers at 0.940<!--local,50,64,brindle,recall--> in
1.03<!--local,50,64,brindle,ms--> ms against iterative scan's 0.830<!--local,50,64,pgv_iter,recall--> in 0.64<!--local,50,64,pgv_iter,ms--> ms; both are far below the exact
scan's 25.5<!--local,50,-,exact,ms--> ms. Half the rows match, so a typical query starts inside or
beside the matching region and seldom needs to bridge.

**Post-filtering is the fastest column at every tight point and the least
useful.** 0.033<!--local,1,256,pgv_post,recall--> recall means it found, on average, a third of one of the ten rows
the query asked for. Speed on a wrong answer is not a trade-off.

**The wide beam is where Brindle still costs more.** At `ef_search` 256 it
takes 8.68<!--local,10,256,brindle,ms--> to 15.6<!--local,1,256,brindle,ms--> ms at the tight end: slower than iterative scan at 10%
and 5%, and at 1% slower than the exact scan, though still well ahead of
iterative scan's 47.5<!--local,1,256,pgv_iter,ms--> ms there.

### pgvector's figure is a range, not a number

pgvector's build is randomised and Brindle's is not — a point this document makes
at length above, and which an earlier draft of *this* section then ignored by
quoting one run as though it were the value.

The harness rebuilds pgvector's index three times at the headline point and
reports each. Across 24 builds on this server, four in each of six runs,
iterative-scan recall at 1% correlated ranges **0.080 – 0.100**. Brindle's figure
at that point is identical in every run. In the run above the three rebuilds took
45–48 ms.

### What pgvector's scan budget actually buys

pgvector's iterative scan is bounded by two settings, and **they bind in
sequence** — which is why two earlier drafts of this section got it wrong from
opposite directions. Measured at 1% correlated, `ef_search` 64, by the harness
itself (`=== what the pgvector scan budget buys ===`):

| mode | `max_scan_tuples` | `scan_mem_multiplier` | recall | p50 |
|---|---|---|---|---|
| relaxed_order | 20 000 (default) | 1 (default) | 0.090 | 51.3 ms |
| relaxed_order | 20 000 | 8 | 0.090 | 46.5 ms |
| relaxed_order | 1 000 000 | 1 | 0.217 | 92.6 ms |
| relaxed_order | 1 000 000 | 8 | **0.830** | 145.4 ms |
| strict_order | 1 000 000 | 8 | 0.060 | 136.0 ms |

**Raising `scan_mem_multiplier` alone changes nothing**: the first two rows of
that table have the same recall, because `max_scan_tuples` binds first. Raising
tuples alone helps a little; only both together get pgvector near its ceiling.

So pgvector's best case at 1% correlated is the fourth row above, against
Brindle's 0.940<!--local,1,64,brindle,recall--> at 5.67<!--local,1,64,brindle,ms--> ms: still behind on recall, and about 25 times
slower. `relaxed_order` is the better mode; `strict_order` at the same open budget
is the last row.

### Uncorrelated predicate — where Brindle does *not* win

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | **0.987** / 0.85 ms | 0.943 / **0.58** | 0.943 / 0.83 | 1.000 / 23.4 |
| 50% | 256 | **0.993** / 1.32 | 0.953 / **0.76** | 0.953 / 0.92 | " |
| 10% | 64 | **0.997** / 0.95 | 0.963 / 0.84 | 0.580 / **0.83** | 1.000 / 14.9 |
| 10% | 256 | **0.997** / 2.55 | 0.967 / **0.89** | 0.967 / 1.01 | " |
| 5% | 64 | **0.993** / 1.32 | 0.967 / 1.10 | 0.250 / **0.85** | 1.000 / 13.9 |
| 5% | 256 | **0.993** / 3.91 | 0.967 / **0.98** | 0.923 / 1.21 | " |
| 1% | 64 | 0.893 / 3.14 | **0.960** / 2.85 | 0.033 / **0.89** | 1.000 / 13.1 |
| 1% | 256 | **0.973** / 9.10 | 0.963 / 3.14 | 0.213 / **1.45** | " |

When matching rows are spread through every neighbourhood, iterative scan is
excellent. **It is faster than Brindle in every cell.** At the default beam Brindle
takes 10% longer at 1% (3.14<!--spread,1,64,brindle,ms--> ms against 2.85<!--spread,1,64,pgv_iter,ms-->) and 48% longer at 50%; at the wide one it
takes three to four times as long from 10% down.

**Do not read the recall columns as a Brindle win.** This run drew a weak pgvector
build. Across six runs on this server, in all but one cell from 50% to 5% Brindle
was ahead of iterative scan in three runs and level or behind in the other three,
depending on which build pgvector drew. (At 10% with the default beam it was ahead
in all six.) At 1% it did not depend on the build: iterative scan was ahead in
every run at the default beam, and Brindle in every run at the wide one.

Brindle has no edge to expect here. With matches everywhere, pulling more candidates
finds them, and there is nothing for predicate-aware traversal to be clever
about. Brindle's advantage is about *reaching* matching rows that are somewhere
else; where they are not somewhere else, it has none to offer, and this table is
what that looks like.

### Recall is not flat in selectivity, and the shape is not a defect

Brindle's correlated recall in the table above is not monotonic in selectivity:
it dips in the middle and recovers at the tight end. The dip in the middle is a
**budget** effect, not a regime where something breaks — more budget converts
into recall at every point:

| correlated | ef 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|
| 10% | 0.770 | 0.877 | 0.923 | 0.987 |
| 5% | 0.693 | 0.840 | 0.873 | 0.980 |
| 1% | 0.940 | 0.957 | 0.967 | 0.983 |

A *moderately* selective correlated filter is the hardest shape: the matching
set is large enough (5 000–10 000 rows) that the beam fills with rows that match
but are not near, and the search stops with its budget nominally spent. At 1%
the matching region is small and tight enough to cover; at 50% most of a query's
true neighbours already match. All three are within a couple of points of the
exact answer by `ef_search` 4096, as the ladder above shows — at a latency this
file does not measure.

That the curve keeps rising is itself load-bearing. Until recently it did not:
a selective filter fragmented the matching subgraph and traversal explored one
component and stopped, so `ef_search` bought *nothing* past a ceiling around
0.53. Both that and the reach failure are fixed; see `docs/FILTERING.md` § 2(c)
and § 2(d).

### Caveats specific to this comparison

- **`shared_buffers` matters here more than anywhere else in this file.** This
  sweep alternates the engines query by query, so at Postgres's default 128 MB
  Brindle's and pgvector's indexes evict each other.
- **pgvector's index must not spill.** It builds inside `maintenance_work_mem`
  and warns when it does not fit; the first run of this sweep left the default
  and built a degraded graph, which would have flattered Brindle. The harness now
  raises the setting and **fails** if the index still exceeds it.
- The "build parameters" row the harness prints shows `hnsw.iterative_scan` as
  `off`: the scan-budget and rebuild blocks reset it before the report runs. The
  measured `pgv_iter` arm ran at `relaxed_order`, as below.
- `hnsw.iterative_scan = relaxed_order`, which is the better of pgvector's two
  modes here — measured, `strict_order` falls far below `relaxed_order` at an
  open scan budget (the last two rows of the scan-budget table) —
  with `hnsw.ef_search` 64, above
  pgvector's own default of 40. Scan-budget settings are at their defaults in the
  tables above, and their effect is measured by the harness rather than asserted.
- **`brindle.ef_search` and `hnsw.ef_search` do not budget the same thing.**
  Brindle's is spent on *matching* nodes alone; pgvector's counts every candidate
  it considers. Equal numeric `ef` is therefore not equal work, and the recall
  columns should not be read as "same budget, different recall". The latency
  columns are what make the work comparable, which is why they are printed beside
  every recall figure rather than in a separate table.
- 30 query vectors per point, one connection, warm. Latency moves between runs by
  a few percent on the larger figures and more on the sub-2 ms cells, where a
  tenth of a millisecond is a large share of the total; recall is deterministic on
  Brindle's side and moves on pgvector's, whose build is randomised (see the note
  further up).
- The same `-march=native` asymmetry described in the unfiltered comparison
  applies here unchanged.
- **Both sides build at `m = 16`, `ef_construction = 64`, and Brindle at
  `gamma = 1.0`** — the harness prints all four so it cannot drift. `gamma` is read from
  `reloptions` with a fallback, because `reloptions` omits options left unset and
  would otherwise drop it silently from a row whose whole purpose is that it
  cannot drift. `gamma` is
  the edge-density knob that exists for exactly this problem, and it is at its
  *off* value: none of the result above is bought with a denser graph.
- **The uncorrelated label is not a neutral control, though it is a fair one.**
  It is `ntile(100)` over `hashint4(id)`, and the fixture is inserted in `id`
  order, so it ranks perfectly with physical heap order (measured correlation
  1.000 against `ctid`, versus -0.004 for the correlated label). `lbl_spread <= t`
  therefore selects the t% earliest-inserted rows — which in an HNSW build are the
  rows most likely to hold high levels and rich connectivity. Both engines index
  the same rows in the same order, so nothing here is one-sided, but "uncorrelated
  with the vector" is not the same as "uncorrelated with everything".
- The correlated label is built from distance to a single reference point.
  Several reference points would separate "this shape is hard" from "this
  geometry was unlucky"; one is a limitation, not a result.
- Re-running `selectivity.sql` against a database it has already swept does not
  reproduce: its label `UPDATE` rewrites every row, so a second run finds a
  different physical order, `ambuild` scans it in that order, and the graph is
  different. Measured, the 50%-correlated recall moved from its published value to 0.803 on the re-run. The driver creates
  a fresh database per run; do not shortcut it.

## What this baseline does not show

- Nothing about **filters on real data**. SIFT1M is real but carries no attributes,
  so every filtered figure is on generated vectors and labels. Nor about text
  embeddings, which have more dimensions than either fixture.
- Nothing about **concurrency**. Single session, single query at a time. Reads
  never block each other or writers, but writes to one index are serialized,
  and no figure here measures what that costs under load.
- Nothing about **cold cache or an index larger than memory**. Everything here
  is warm, and both indexes fit in `shared_buffers`; the first queries after a
  restart pay to read pages from disk.
- No **tuning**. Defaults throughout, deliberately: a baseline optimized against
  is not a baseline.

## Follow-ups this baseline argues for

- **AVX2 distance kernels**, chosen at run time. pgvector has them by building for
  one machine. A prototype took about two thirds of the time of the current ones.
- **Two smaller page re-reads in the scan.** It looks up the heap address of every
  row it found before any is asked for, and reads a node again to learn where its
  neighbor list is.
- **A parallel build.** pgvector's default build uses three processes to Brindle's
  one, and finishes in under a third of the time.
- **Smaller inline attributes.** Every value takes nine bytes beside every edge,
  and most are small integers. Packing them would shrink an index with attribute
  columns, and with it the cost to unfiltered queries.
- **Recall plateaus at 0.974 and more budget does not help.** Between
  `ef_search` 128 and 256 recall does not move. That ceiling is build quality,
  not search effort: at `ef_construction = 64` the graph does not contain the
  edges a wider search would need. Raising build parameters is the lever, and
  measuring that trade is not in this baseline's scope.
- **Neighbour selection.** At matched build parameters the recall gap to
  pgvector runs from Brindle 0.006 ahead to 0.014 behind, depending on which of
  pgvector's randomised builds you draw — so whether Brindle's neighbour
  selection costs any recall at all is open. Settling it needs many builds on
  both sides, which means varying Brindle's seed too.
- **`maintenance_work_mem` is ignored by the build.** Not a tuning knob, a
  missing behaviour: the build allocates its graph without bound in backend
  memory.
- **A cold-cache number** — after a restart with the OS cache dropped — is now
  meaningful for both sides, since both read the same kind of pages.
