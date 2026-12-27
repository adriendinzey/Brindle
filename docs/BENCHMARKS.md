# Brindle — Performance Baseline

Honest numbers for the index: how long it takes to build, how long a query
takes, how much of the true answer it finds, and what an insert costs, against
pgvector on the same rows.

Read the caveats before quoting anything here. Two of the numbers below say more about
the fixture than about Brindle, and one of them looks alarming until you know why.

> **The figures published with 0.1.0 were wrong, and this file replaces them.**
> They came from the Postgres that `cargo pgrx init` builds, which has assertions
> compiled in and fills every allocation with random bytes. That is right for
> tests. For timing it is not: it slowed every engine, and pgvector more than
> Brindle, so it hid part of Brindle's gap. 0.1.0 was published as 13% slower than
> pgvector on an unfiltered query. On a normal server it was about 40% slower.
> Everything here was measured on a normal server. Recall does not depend on the
> server, except on the uniform fixture, whose vectors do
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
thrown away. These were made in one afternoon, on eight cores of which one or two were
busy with something else.

Nothing here runs in CI. Timing on a shared runner is noise, and no number in
this file should ever gate a merge.

## What was measured

| | |
|---|---|
| Version | 0.3.0 plus the parallel build |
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

## Results

### Clustered fixture — the one worth comparing against later

100 centroids with local noise, which is roughly how real embeddings sit:
locally dense, globally separated.

| `ef_search` | p50 | p95 | recall@10 |
|---|---|---|---|
| 1 (control) | 0.13 ms | 0.19 ms | — |
| 16 | 0.27 ms | 0.38 ms | 0.835 |
| 32 | 0.35 ms | 0.45 ms | 0.955 |
| 64 | 0.47 ms | 0.62 ms | 0.993 |
| 128 | 0.63 ms | 0.78 ms | 1.000 |
| 256 | 0.86 ms | 1.12 ms | 1.000 |

Build: **13.2 s** at the default settings, which let two threads help the backend's
own, and 33.7 s without them. Index: **73 MB** (heap: 56 MB).

Every query reads the index through the shared buffer cache. The table is warm in
the ordinary Postgres sense: the index fits in `shared_buffers` and the sweep runs
after a warm-up. A query after a server restart, before the pages are cached,
would cost more. That cold case is not measured here.

Recall reproduces to three decimals on every run: the build takes a fixed RNG seed,
and gives the same graph with any number of helping threads, or none. Latency moves a
few percent between runs, which is why it is quoted to two decimals and no further,
and why the search-cost table below is measured as a paired difference rather than
read off this one.

### Uniform fixture — the worst case, and a lesson

Every component independent and uniform.

| `ef_search` | p50 | p95 | recall@10 |
|---|---|---|---|
| 1 (control) | 0.17 ms | 0.27 ms | — |
| 16 | 0.49 ms | 0.74 ms | 0.162 |
| 32 | 0.74 ms | 1.12 ms | 0.257 |
| 64 | 1.24 ms | 1.87 ms | 0.369 |
| 128 | 2.36 ms | 3.23 ms | 0.517 |
| 256 | 4.29 ms | 6.12 ms | 0.669 |

Build: **24.1 s** at the default settings, 68.5 s on one thread. Index: **73 MB**.

Recall of 0.16 looks like a broken index. It isn't. In 128 uniform dimensions
distances concentrate: the benchmark measures it directly, and the 1000th
nearest neighbour sits at **1.139×** the distance of the 1st (0.961 → 1.332 on
the clustered fixture, a ratio of **1.386**). A greedy graph walk has almost no
gradient to follow, so no amount of `ef_search` rescues it — and the pgvector
control below scores the same on the same data.

This is the number to hold onto when reading anyone's ANN benchmark, including
this one: **recall is a property of the dataset at least as much as of the
index.** Realistic recall against public datasets with published ground truth
is measured [further down](#on-a-public-dataset-sift1m).

This fixture's vectors depend on the server, not only on the seed: they are generated
inside a hash aggregate that spills, and what spills depends on how much memory each
allocation takes. The figures published with 0.1.0 (0.375 at `ef_search` 64) describe
different vectors. 0.1.0 on these ones scores 0.349, and 0.2.0, which like it linked
rows one at a time, 0.332. One fixture cannot tell those two apart, because a change in the last digit of
a distance sends the build down another path, so they were also compared outside
Postgres over 24 sets of 100 000 uniform vectors: their mean recall agrees to within
0.002 at `ef_search` 16, 64 and 256. The clustered fixture is not generated that way
and is the same everywhere.

## What changed since 0.1.0

Two things since 0.2.0 are described below the table: reading each row once, and the
parallel build. The table itself compares the released 0.1.0 with the code that became
0.2.0, on the same server, the same night, runs alternating. Clustered fixture:

| | 0.1.0 | 0.2.0 |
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

Three changes account for the table:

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

### Reading each row once

Since 0.3.0 a scan reads each candidate's page once. Before, it read the page for the
distance and again to see whether the row was deleted. The effect was measured on its
own, by swapping the two builds of the library over the same indexes, twelve passes in
alternating order, each query counting at its median:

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

### The parallel build

After 0.3.0, a build can use several threads. Past the first 1000 rows it links rows
512 at a time ([STORAGE.md § 7.1](STORAGE.md#71-build)).
`max_parallel_maintenance_workers` says how many threads may help, 2 by default.

| | one thread | two helpers (default) | |
|---|---|---|---|
| 100 000 rows, clustered | 33.7 s | **13.2 s** | 2.6× |
| 100 000 rows, uniform | 68.5 s | **24.1 s** | 2.8× |
| SIFT1M | 722 s | **252 s** | 2.9× |

Each is the mean of two builds, except SIFT1M on one thread, which was built once. Seven
helpers built the clustered fixture in 7.4 s with 0.4.0 (one-off).

**Every build of the same rows gives the same index,** byte for byte. In 0.4.0 one without
helpers still linked rows one at a time, as 0.3.0 did, and its index found less: recall at
`ef_search` 64 was 0.966 instead of 0.993 on the clustered fixture
([not by luck](#how-much-recall-depends-on-the-build)) and 0.332 instead of 0.369 on the
uniform one. On SIFT1M it was the same.

**Why batches find more.** Above the bottom layer a search follows a single candidate, and
on clustered rows it sometimes ends in the wrong cluster. A row placed by such a search is
linked to nothing near it. A batch also compares its rows with each other, which gives
most of them a way back. Of 100 000 clustered rows, 47 to 61 had no neighbor in their own
cluster when linked one at a time, and 7 to 13 with batches (five seeds, outside
Postgres). With that comparison turned off, batches find no more than single rows do.

**What it costs without helpers.** 0.4.0 and the code after it took turns on the same
tables, twice each on the generated rows and once on SIFT1M:

| | 0.4.0 | now |
|---|---|---|
| clustered, one thread | 34.4 – 35.7 s | 34.2 – 35.4 s |
| clustered, two helpers | 15.1 – 15.9 s | **13.3 – 13.5 s** |
| uniform, one thread | 78.7 – 80.2 s | **65.8 – 68.4 s** |
| uniform, two helpers | 21.5 – 23.1 s | 22.6 – 22.8 s |
| SIFT1M, one thread | **763 s** | 816 s |
| SIFT1M, two helpers | 266 s | 256 s |

So a million rows take 7% longer on one thread, for an index that finds the same there.
That is the price of a setting not deciding what an index finds, and only a server with
parallelism turned off pays it. The two one-thread builds of SIFT1M ran side by side.
Build times here move by up to a fifth from one day to another, pgvector's too, so
compare figures within a table and not between them.

Batches save work as well as adding some. A row that many new ones link to has its list
pruned once for the whole batch, and lists that need the same vectors are now pruned one
after another, while those are still in the processor's cache.

**One kind of search got slower with batches.** Both graphs were compared with the queries
taking turns, unfiltered and with four filters, at `ef_search` 64 and 256 (one-off, five
timed passes). In nine of the ten cases the pages read were within 2% and the median time
within 7% either way. The tenth, scattered matches at 1% with `ef_search` 256, read 9%
more pages and took 26% longer.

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
| 16 | +0.14 ms | +0.32 ms |
| 32 | +0.22 ms | +0.56 ms |
| 64 | +0.33 ms | +1.08 ms |
| 128 | +0.49 ms | +2.19 ms |
| 256 | +0.73 ms | +4.12 ms |

**Read these as a scale from one run, not as calibrated per-point values.**

Two things are robust. **Search is most of a query**: at `ef_search = 256` it is
0.73 of 0.86 ms clustered and 4.12 of 4.29 ms uniform. And **on the uniform
fixture the cost roughly doubles as the budget doubles**, because in 128 uniform
dimensions the walk has no gradient to converge on and spends everything it is
given, and still reaches only 0.669 recall.

It would be tidy to say the clustered walk converges early and leaves its budget
unused, and the recall column forbids it: recall climbs 0.835 → 0.993 between
`ef_search` 16 and 64, so the search is plainly finding more in that range.
Convergence is a fair description only from 128 to 256, where recall has reached
1.000.

**The tail is tight.** The p95 of the same paired deltas is +0.25 to +0.96 ms
clustered, at most about 1.8× the median at any point.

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
run's 2 000-row build took 296 ms on one thread, about 0.15 ms a row), and writers to
one index queue behind each other. So a bulk load is still faster as `COPY` followed
by `CREATE INDEX` than as inserts into an existing index.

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
| 16 | **0.27 ms** | 0.29 ms | 0.835 | 0.806 |
| 32 | 0.35 ms | **0.32 ms** | 0.955 | 0.921 |
| 64 | 0.47 ms | **0.40 ms** | 0.993 | 0.956 |
| 128 | 0.63 ms | **0.51 ms** | 1.000 | 0.963 |
| 256 | 0.86 ms | **0.67 ms** | 1.000 | 0.963 |

| | Brindle | pgvector |
|---|---|---|
| build, default settings (two helpers) | 13.2 s | **11.6 s** |
| build, `max_parallel_maintenance_workers = 0` | 33.7 s | **24.6 s** |
| index size | **73 MB** | 79 MB |

**Latency at equal `ef_search`: level at a small beam, behind as it grows.** Brindle
is slightly ahead at `ef_search = 16` and slower from 32 up: by 18% at 64 and 28% at
256. The gap widens with the beam, so it is in the per-node work and not in a fixed
cost. The obvious candidates are listed under the asymmetries below.

**How large the gap is depends on how it is measured.** The table times each engine in
a run of its own. With the two taking turns query by query, as the [SIFT1M
comparison](#on-a-public-dataset-sift1m) does, Brindle took 4–7% longer at 16, 8–11%
at 64 and 11–14% at 256, in three repeats on these same rows, with 0.2.0. Whether the
query is planned each time or its plan reused makes no difference to that: planning
costs either engine 0.03 to 0.04 ms.

**Build: 14% slower** with the settings both engines ship with, and 1.4× on one process
each. The engines took turns, two builds of each kind, and the table has the means. pgvector's helpers are Postgres parallel workers, Brindle's are
threads of the one backend, and the same setting limits both.

**Index size: Brindle's is about 8% smaller.**

**Recall: Brindle is ahead at every point here.** So equal `ef_search` is not equal
work for equal answers on this fixture: Brindle at 32 finds what this pgvector build
finds at 64 (0.955 and 0.956) and takes 0.35 ms against 0.40. Do not carry that over to
other data. On [SIFT1M](#on-a-public-dataset-sift1m) the two have the same recall and
pgvector is faster. Read the next section too before quoting either.

### How much recall depends on the build

pgvector's build is randomised, and its recall moves between builds. Brindle's takes a
fixed RNG seed, so it gives the same graph, and the same recall to three decimals, in
every run of this benchmark. The middle column is the graph that 0.3.0 built, linking rows
one at a time, on the same rows. Across all eight clustered pgvector builds measured on
this server:

| `ef_search` | Brindle | Brindle 0.3.0 | pgvector (8 builds) |
|---|---|---|---|
| 16 | 0.835 | 0.814 | 0.804 – 0.831 |
| 32 | 0.955 | 0.932 | 0.915 – 0.946 |
| 64 | **0.993** | 0.966 | **0.956 – 0.980** |
| 128 | 1.000 | 0.974 | 0.963 – 0.987 |
| 256 | 1.000 | 0.974 | 0.963 – 0.987 |

**Those are observed minima and maxima over a sample, not bounds**, and any single
figure for pgvector, including the 0.956 in the table above, is one sample rather than
the value.

A fixed seed makes Brindle's figure repeatable, not typical, so other seeds were tried
too: five, outside Postgres, on these rows with 300 queries. At `ef_search` 64 batches
scored 0.988 to 0.992 and rows linked one at a time 0.961 to 0.971. The gap between them
is not luck, and [its cause](#the-parallel-build) is known.

### The control that makes the fixture point

Both implementations, same uniform fixture, same queries, same ground truth:

| `ef_search` | Brindle | pgvector |
|---|---|---|
| 16 | 0.162 | 0.145 |
| 32 | 0.257 | 0.225 |
| 64 | 0.369 | 0.347 |
| 128 | 0.517 | 0.486 |
| 256 | 0.669 | 0.650 |

A mature implementation scores within about three points of Brindle at every
point on uniform 128-dimensional data. That is the strongest available evidence
that the number measures the dataset and not the index, and it is why the recall
figures in this file should never be quoted without the fixture they came from.
Latency follows the same pattern as the clustered fixture: 1.24 ms against 1.01 ms
at `ef_search = 64`.

On one process both sides also build at least twice as slowly on this fixture (Brindle
68.5 s against 33.7 s; pgvector 60.4 s against 24.6 s): structure makes neighbour
selection converge faster, for both implementations. With the default helpers the two
take about as long, 24.1 s and 23.8 s.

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
| 16 | 0.826 | 0.831 | 1,602 | **1,780** | 0.62 ms | **0.55 ms** |
| 32 | 0.914 | 0.917 | 1,028 | **1,138** | 0.98 ms | **0.89 ms** |
| 64 | 0.965 | 0.967 | 628 | **695** | 1.63 ms | **1.49 ms** |
| 128 | 0.989 | 0.989 | 355 | **392** | 2.91 ms | **2.65 ms** |
| 256 | 0.997 | 0.997 | 203 | **225** | 5.14 ms | **4.61 ms** |
| 512 | 0.999 | 0.999 | 114 | **125** | 9.08 ms | **8.31 ms** |

| | Brindle | pgvector |
|---|---|---|
| build, default settings (two helpers) | 252 s | **201 s** |
| build, one process | 816 s | **584 s** |
| index size | **726 MB** | 782 MB |

**The same recall, about 10% slower.** At equal `ef_search` the two are within half a
point of recall of each other everywhere, and Brindle's median latency is 9–11% higher
at all eleven points measured. The build is 25% slower, and 1.4× on one process. This is
the job pgvector is built for, and Brindle's design does nothing extra for it. How much
of the gap comes from that design is not known: pgvector is also compiled for this
processor and Brindle is not ([the
asymmetries](#ways-this-comparison-is-still-not-apples-to-apples) apply here too).

How it was measured:

- **Build times** were measured again after 0.4.0. With helpers they are the mean of two
  builds of each engine, taking turns: 256 s and 249 s, 200 s and 202 s. The 0.4.0 write-up
  had 221 s for pgvector, from one build. On one process the two ran side by side, once,
  with a third build beside them. On its own, another night, Brindle's took 722 s.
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
| 50% | 64 | **0.943** / 1.13 ms | 0.847 / **0.75** | 0.690 / 0.88 | 1.000 / 27.0 |
| 50% | 256 | **0.970** / 1.72 | 0.853 / **0.98** | 0.753 / 1.19 | " |
| 10% | 64 | **0.777** / 3.78 | 0.667 / 4.99 | 0.167 / **0.93** | 1.000 / 16.6 |
| 10% | 256 | **0.943** / 9.39 | 0.693 / 4.93 | 0.203 / **1.48** | " |
| 5% | 64 | **0.693** / 4.18 | 0.640 / 5.38 | 0.113 / **0.95** | 1.000 / 15.3 |
| 5% | 256 | **0.833** / 10.4 | 0.670 / 5.76 | 0.143 / **1.47** | " |
| 1% | 64 | **0.980** / 5.97 | 0.087 / 53.1 | 0.030 / **0.95** | 1.000 / 13.8 |
| 1% | 256 | **1.000** / 16.7 | 0.090 / 52.5 | 0.033 / **1.52** | " |

`exact` is a sequential scan with the index disabled; it has no `ef_search`, so
one figure covers both rows.

**Recall is what nobody else reaches, and at the default beam it is the faster
index too.** At 1% selectivity Brindle answers at 0.980<!--local,1,64,brindle,recall--> recall in 5.97<!--local,1,64,brindle,ms--> ms.
pgvector's iterative scan reaches 0.087<!--local,1,64,pgv_iter,recall--> in 53.1<!--local,1,64,pgv_iter,ms--> ms: Brindle finds eleven
times as many of the true rows in about a ninth of the time. The exact scan,
always correct, takes 13.8<!--local,1,-,exact,ms--> ms, more than twice Brindle's latency for the last two
points of recall. At 10% and 5% the picture is the same: Brindle is ahead of
iterative scan on recall and on latency, and faster than the exact scan.

**At 50% iterative scan is faster.** Brindle answers at 0.943<!--local,50,64,brindle,recall--> in
1.13<!--local,50,64,brindle,ms--> ms against iterative scan's 0.847<!--local,50,64,pgv_iter,recall--> in 0.75<!--local,50,64,pgv_iter,ms--> ms; both are far below the exact
scan's 27.0<!--local,50,-,exact,ms--> ms. Half the rows match, so a typical query starts inside or
beside the matching region and seldom needs to bridge.

**Post-filtering is the fastest column at every tight point and the least
useful.** 0.033<!--local,1,256,pgv_post,recall--> recall means it found, on average, a third of one of the ten rows
the query asked for. Speed on a wrong answer is not a trade-off.

**The wide beam is where Brindle still costs more.** At `ef_search` 256 it
takes 9.39<!--local,10,256,brindle,ms--> to 16.7<!--local,1,256,brindle,ms--> ms at the tight end: slower than iterative scan at 10%
and 5%, and at 1% slower than the exact scan, though still well ahead of
iterative scan's 52.5<!--local,1,256,pgv_iter,ms--> ms there.

### pgvector's figure is a range, not a number

pgvector's build is randomised and Brindle's is not — a point this document makes
at length above, and which an earlier draft of *this* section then ignored by
quoting one run as though it were the value.

The harness measures three builds of pgvector's index at the headline point and
reports each. Over the six made for this version, in two runs, iterative-scan recall at
1% correlated ranges **0.057 – 0.120**; 24 builds in earlier sessions gave 0.080 – 0.100.
Brindle's figure at that point is identical in every run. In the run above the three
took 52–64 ms.

### What pgvector's scan budget actually buys

pgvector's iterative scan is bounded by two settings, and **they bind in
sequence** — which is why two earlier drafts of this section got it wrong from
opposite directions. Measured at 1% correlated, `ef_search` 64, by the harness
itself (`=== what the pgvector scan budget buys ===`):

| mode | `max_scan_tuples` | `scan_mem_multiplier` | recall | p50 |
|---|---|---|---|---|
| relaxed_order | 20 000 (default) | 1 (default) | 0.087 | 53.4 ms |
| relaxed_order | 20 000 | 8 | 0.087 | 53.0 ms |
| relaxed_order | 1 000 000 | 1 | 0.163 | 111.9 ms |
| relaxed_order | 1 000 000 | 8 | **0.867** | 172.5 ms |
| strict_order | 1 000 000 | 8 | 0.053 | 156.1 ms |

**Raising `scan_mem_multiplier` alone changes nothing**: the first two rows of
that table have the same recall, because `max_scan_tuples` binds first. Raising
tuples alone helps a little; only both together get pgvector near its ceiling.

So pgvector's best case at 1% correlated is the fourth row above, against
Brindle's 0.980<!--local,1,64,brindle,recall--> at 5.97<!--local,1,64,brindle,ms--> ms: still behind on recall, and about 29 times
slower. `relaxed_order` is the better mode; `strict_order` at the same open budget
is the last row.

### Uncorrelated predicate — where Brindle does *not* win

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | **0.993** / 0.90 ms | 0.990 / **0.62** | 0.990 / 0.89 | 1.000 / 24.8 |
| 50% | 256 | **1.000** / 1.51 | **1.000** / **0.91** | **1.000** / 1.08 | " |
| 10% | 64 | **0.997** / 1.03 | 0.993 / 1.00 | 0.573 / **0.93** | 1.000 / 15.7 |
| 10% | 256 | 0.997 / 2.99 | **1.000** / **0.97** | **1.000** / 1.30 | " |
| 5% | 64 | 0.993 / 1.42 | **1.000** / 1.18 | 0.247 / **0.93** | 1.000 / 14.7 |
| 5% | 256 | 0.993 / 4.33 | **1.000** / **1.14** | 0.960 / 1.41 | " |
| 1% | 64 | 0.893 / 3.45 | **0.963** / 2.95 | 0.030 / **0.93** | 1.000 / 13.4 |
| 1% | 256 | **0.967** / 12.2 | **0.967** / 3.17 | 0.217 / **1.48** | " |

When matching rows are spread through every neighbourhood, iterative scan is
excellent. **It is faster than Brindle in every cell.** At the default beam Brindle
takes 17% longer at 1% (3.45<!--spread,1,64,brindle,ms--> ms against 2.95<!--spread,1,64,pgv_iter,ms-->) and 44% longer at 50%; at the wide one it
takes three to four times as long from 10% down.

**The recall columns depend on which build pgvector drew.** This run drew a strong one.
In the other run made for this version Brindle was ahead of iterative scan in every cell
from 50% to 5%; here it is level or behind in four of those six. At 1% iterative scan
was ahead both times at the default beam.

Brindle has no edge to expect here. With matches everywhere, pulling more candidates
finds them, and there is nothing for predicate-aware traversal to be clever
about. Brindle's advantage is about *reaching* matching rows that are somewhere
else; where they are not somewhere else, it has none to offer, and this table is
what that looks like.

### Recall is not flat in selectivity, and the shape is not a defect

Brindle's correlated recall in the table above is not monotonic in selectivity:
it dips in the middle and recovers at the tight end. The dip in the middle is a
**budget** effect, not a regime where something breaks — more budget converts
into recall until there is none left to find:

| correlated | ef 64 | 256 | 1024 | 4096 |
|---|---|---|---|---|
| 10% | 0.777 | 0.943 | 0.953 | 0.987 |
| 5% | 0.693 | 0.833 | 0.913 | 1.000 |
| 1% | 0.980 | 1.000 | 1.000 | 1.000 |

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
- **Cheaper pruning.** On the clustered fixture three threads spent 8.8 of 14.2 s
  cutting full neighbour lists back to size, and computed most distances for that again
  each time (one-off, outside Postgres). A better order has since saved about 2 s of it.
  pgvector remembers the distances.
- **Smaller inline attributes.** Every value takes nine bytes beside every edge,
  and most are small integers. Packing them would shrink an index with attribute
  columns, and with it the cost to unfiltered queries.
- **More than one candidate on the way down.** Above the bottom layer a search follows a
  single node, and on clustered rows it sometimes ends in the wrong cluster. Following
  eight took recall at `ef_search` 64 from 0.961 – 0.981 to 0.981 – 0.991 on indexes whose
  rows were linked one at a time (four seeds, outside Postgres). It would help existing
  indexes without a rebuild, and later inserts, which are still linked that way. What it
  costs has not been measured properly.
- **`maintenance_work_mem` is ignored by the build.** Not a tuning knob, a
  missing behaviour: the build allocates its graph without bound in backend
  memory.
- **A cold-cache number** — after a restart with the OS cache dropped — is now
  meaningful for both sides, since both read the same kind of pages.
