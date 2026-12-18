# Brindle — Performance Baseline

Honest numbers for the index: how long it takes to build, how long a query
takes, how much of the true answer it finds, and what an insert costs, against
pgvector on the same rows.

Read the caveats before quoting anything here. Two of the numbers below say
more about the fixture than about Brindle, and one of them looks alarming until
you know why.

> **Every figure below was measured on paged storage** — the index stored in
> Postgres pages and read through the shared buffer cache (`docs/STORAGE.md`,
> on-disk format version 4). The first baseline was taken on an interim format
> that decoded the whole index into each backend's memory; what changed between
> the two is in [What paged storage changed](#what-paged-storage-changed), and
> those older figures appear nowhere else in this file.

## How to reproduce

```bash
SHARED_BUFFERS=1GB SHAPE=clustered PGVECTOR=1 scripts/bench_index.sh   # clustered + comparison
SHARED_BUFFERS=1GB PGVECTOR=1 scripts/bench_index.sh                   # uniform + comparison
```

**Every measurement in this file comes from those two runs**, except three
sections that are their own run sets under their own commands, named where they
appear: the filtered-search section near the end, the insert-cost table, and the
before-and-after table for paged storage, whose "before" column is quoted from
the previous version of this file. One more run set is quoted only to show what
the default buffer size does: the same four commands with `SHARED_BUFFERS`
unset, cited where it appears (the `shared_buffers` notes, and one pgvector
build in the recall-range table). A few figures are deliberately drawn from
outside any of them, and each says so where it appears: the pgvector recall
table across repeated builds, which is multi-run by construction because its
subject is how far a randomised build moves; the plpgsql timing floor of
~0.016 ms; and the check that `max_parallel_maintenance_workers = 0` really took
effect, an out-of-band look at `pg_stat_activity`. No figure is silently carried
in from a run this file does not name.

Each command builds the extension in release mode, starts the worktree's own
Postgres, generates the data, and prints the tables below. Dropping
`PGVECTOR=1` runs the same measurement without the comparison; keeping it needs
pgvector installed into the same PostgreSQL (`make && make install` with
`PG_CONFIG` pointing at the pgrx install). Knobs (`ROWS`, `DIMS`, `QUERIES`,
`K`, `SHAPE`, `PG`, `SHARED_BUFFERS`) are documented at the top of the script.

That "one run set" rule is not pedantry. An earlier draft of this file quoted
build times and latencies from three different runs under a single commit
stamp, and the figures contradicted each other — the same configuration
appeared as 110.6 s, 112.6 s and 113.6 s in three places. Latency moves a few
percent between sessions on this machine, so figures are only comparable within
a run set.

Nothing here runs in CI. Timing on a shared runner is noise, and no number in
this file should ever gate a merge.

## What was measured

| | |
|---|---|
| Commit | `40bfa63` — `main` at `f927423` plus the driver's `SHARED_BUFFERS` setting; no index code differs. Paged storage, on-disk format version 4 |
| Machine | Intel i7-9700K @ 3.6 GHz, 8 cores, 15 GB RAM, WSL2 (kernel 6.18) |
| PostgreSQL | 17.10, pgrx-managed, default `postgresql.conf` except `shared_buffers = 1GB` (below) |
| pgvector | 0.8.0, its default build flags |
| Build | `cargo build --release`, no `target-cpu` flag (baseline x86-64) |
| Dataset | 100 000 rows × 128 dimensions |
| Queries | 100 query vectors per `ef_search` point, k = 10 |
| Index params | defaults: `m = 16`, `ef_construction = 64` |

**Why `shared_buffers` is raised.** Both indexes are now read through the
shared buffer cache, and Postgres's default 128 MB cannot hold the filtered
run's two indexes (79 MB for pgvector's, and about 76 MB for Brindle's by an
out-of-band `pg_relation_size`) together with the heap. The filtered sweep
alternates the engines query by query, so at the default they compete for the
cache: the exact scan ran markedly slower than at 1 GB at every selectivity,
and pgvector's iterative scan at 1% correlated. Brindle's own figures barely moved, which is how the regression
described in that section was found — it is not a caching effect. 1 GB holds
both indexes and both tables, which is how anyone running either extension
would size the server, and it treats the engines alike. The interim format
never met this because it kept its own copy outside the buffer cache.
[Caveats](#caveats-specific-to-this-comparison) has the 128 MB figures.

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
| 1 (control) | 0.21 ms | 0.26 ms | — |
| 16 | 0.40 ms | 0.51 ms | 0.814 |
| 32 | 0.52 ms | 0.69 ms | 0.932 |
| 64 | 0.69 ms | 0.92 ms | 0.966 |
| 128 | 0.88 ms | 1.21 ms | 0.974 |
| 256 | 1.16 ms | 1.55 ms | 0.974 |

Build: **108.2 s**, single-threaded. Index: **73 MB** (heap: 56 MB).

Every query reads the index through the shared buffer cache, so there is no
separate cold figure for a newly connected backend: it reads the same pages
every other backend does. The table is warm in the ordinary Postgres sense —
the index fits in `shared_buffers` and the sweep runs after a warm-up — and a
query after a server restart, before the pages are cached, would cost more.
That cold-cache case is not measured here.

Recall reproduces to three decimals on every run — the build takes a fixed RNG
seed, and this column is identical to the interim format's, which is the check
that the paged index runs the same search over the same graph. Latency moves a
few percent between runs, which is why it is quoted to two decimals and no
further, and why the search-cost table below is measured as a paired difference
rather than read off this one.

### Uniform fixture — the worst case, and a lesson

Every component independent and uniform.

| `ef_search` | p50 | p95 | recall@10 |
|---|---|---|---|
| 1 (control) | 0.23 ms | 0.31 ms | — |
| 16 | 0.59 ms | 0.81 ms | 0.146 |
| 32 | 0.93 ms | 1.21 ms | 0.249 |
| 64 | 1.51 ms | 1.87 ms | 0.375 |
| 128 | 2.68 ms | 3.20 ms | 0.507 |
| 256 | 4.93 ms | 5.88 ms | 0.663 |

Build: **227.8 s**. Index: **73 MB**.

Recall of 0.15 looks like a broken index. It isn't. In 128 uniform dimensions
distances concentrate: the benchmark measures it directly, and the 1000th
nearest neighbour sits at **1.117×** the distance of the 1st (0.961 → 1.332 on
the clustered fixture, a ratio of **1.386**). A greedy graph walk has almost no
gradient to follow, so no amount of `ef_search` rescues it — and the pgvector
control below scores the same on the same data.

This is the number to hold onto when reading anyone's ANN benchmark, including
this one: **recall is a property of the dataset at least as much as of the
index.** Realistic recall against public datasets with published ground truth
belongs to the ann-benchmarks-style harness, not to this file.

## What paged storage changed

The interim format stored the index as one serialized image. A backend decoded
the whole thing into its own memory on its first scan and answered later scans
from that private copy; an insert was staged in memory and written back as a new
image when its transaction ended. Paged storage replaced all of it: the graph
lives in index pages, scans read nodes through the buffer manager, and an insert
changes only the pages it touches, each change its own WAL record.

Clustered fixture, `ef_search = 64`. The "before" column is quoted from the
previous version of this file (commit `ecbc16c`, same machine, same command);
the "after" column is the run above:

| | interim format | paged storage |
|---|---|---|
| query p50, warm | 0.34 ms | 0.69 ms |
| first query in a newly connected backend | 57.9 ms | no separate cost |
| per-backend memory for the index | ~89 MB decoded copy | none |
| recall@10 | 0.966 | 0.966 |
| index size | 77 MB | 73 MB |
| build | 106.0 s | 108.2 s |

**The warm query got slower, and that is the trade, not a regression to
chase blindly.** The interim format's warm path walked a decoded graph in plain
process memory — no buffer lookups, no locks, nothing to validate. A paged scan
pins and share-locks the pages holding every node it visits, checks what it
reads off them (line-pointer bounds, item lengths, block numbers), and releases
them. The search and the graph are unchanged, so most of the extra ~0.35 ms per
query should be those page visits; the pgrx 0.12 → 0.20 upgrade also landed
between the two measurements and was not measured on its own. What it bought: no 57.9 ms first query per connection, no
~89 MB private copy per backend (a hundred connections no longer hold a hundred
copies), and inserts that no longer rewrite the index. Whether the page path can
be made cheaper is a follow-up below; the comparison with pgvector, which pays
the same kind of cost, says how much room there is.

"No separate cost" for a new backend is a property of the design rather than a
number from this run: there is no per-backend copy left to build. It was not
measured separately.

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
| 16 | +0.19 ms | +0.37 ms |
| 32 | +0.30 ms | +0.70 ms |
| 64 | +0.48 ms | +1.28 ms |
| 128 | +0.67 ms | +2.44 ms |
| 256 | +0.97 ms | +4.67 ms |

**Read these as a scale from one run, not as calibrated per-point values.** On
the interim format, four runs of the clustered measurement disagreed about the
curve's shape; this table is one run, and its shape should not be over-read
either.

Two things are robust. **Search is now most of a query**: at `ef_search = 256`
it is 0.97 of 1.16 ms clustered and 4.67 of 4.93 ms uniform. And **on the
uniform fixture the cost roughly doubles as the budget doubles**, because in 128
uniform dimensions the walk has no gradient to converge on and spends everything
it is given — and still reaches only 0.663 recall.

It would be tidy to say the clustered walk converges early and leaves its
budget unused, and the recall column forbids it: recall climbs 0.814 → 0.966
between `ef_search` 16 and 64, so the search is plainly finding more in that
range. Convergence is a fair description only from 128 to 256, where recall
stops moving.

**The tail is tight now.** The p95 of the same paired deltas is +0.29 to
+1.37 ms clustered, at most about 1.6× the median at any point. On the interim
format it ran 3–16 ms, many times the median; those outliers did not reappear
on pages.

## What an insert costs

Its own run set, at 32 dimensions:

```bash
# DIMS=32 because that is what the table below reports; the driver's default is
# 128, and the sweep knobs keep it from running the full 100k baseline first.
INSERTS=1 DIMS=32 ROWS=2000 QUERIES=5 scripts/bench_index.sh
```

Milliseconds per row. The paged column is that run; the interim column is
quoted from the previous version of this file, measured the same way:

| rows in index | one row per statement: interim → paged | 100 rows in one statement: interim → paged |
|---|---|---|
| 2 000 | 3.82 → 7.30 ms | 0.38 → 6.00 ms |
| 8 000 | 10.56 → 6.84 ms | 0.45 → 6.04 ms |
| 20 000 | 25.88 → **7.23 ms** | 0.61 → 5.96 ms |

**Insert cost no longer depends on the size of the index.** Across a tenfold
growth the paged figures are flat — 6.84 to 7.30 ms a row, with no trend —
where the interim
format's single-row cost grew with the image it rewrote. At 20 000 rows a
single-row insert is already about three and a half times cheaper, and the gap widens with
every row added. That is what paged storage was for.

**Inserting rows together no longer amortizes anything.** The interim format
staged a transaction's rows in memory and wrote the image back once, so a row
inserted with 99 others cost a fraction of a millisecond. Paged inserts each do
the full work in place — a graph search, a handful of page writes and their WAL
records — so a row in a batch costs about what a row on its own does — ten to
sixteen times the interim format's batched figure at these sizes. A bulk load is
therefore much faster as `COPY` followed by `CREATE INDEX` than as inserts into
an existing index, as the README says. Roughly 6 ms per row at 32 dimensions
is also far above what an in-memory build spends per row (the same run's 2 000-row
build took 535 ms, about 0.27 ms a row), which makes it the first thing to
profile; see the follow-ups below.

## Comparison with pgvector

pgvector 0.8.0, built against the same PostgreSQL, indexing **the same rows**,
answering **the same queries**, scored against **the same ground truth**, at
matched `m = 16` and `ef_construction = 64`. Both indexes are now read through
the shared buffer cache, so for the first time this is a comparison of like
storage with like storage.

### Clustered fixture

Both sides warmed and interleaved the same way. That matters: an earlier draft
measured pgvector with the block sweep this file calls invalid on the Brindle
side, which makes a comparison partly a comparison of protocols.

| `ef_search` | Brindle p50 | pgvector p50 | Brindle recall | pgvector recall |
|---|---|---|---|---|
| 16 | 0.40 ms | 0.39 ms | 0.814 | 0.780 |
| 32 | 0.52 ms | 0.45 ms | 0.932 | 0.909 |
| 64 | 0.69 ms | 0.56 ms | 0.966 | 0.954 |
| 128 | 0.88 ms | 0.74 ms | 0.974 | 0.958 |
| 256 | 1.16 ms | 0.99 ms | 0.974 | 0.958 |

| | Brindle | pgvector |
|---|---|---|
| build, parallel (as shipped) | — | 16.0 s |
| build, `max_parallel_maintenance_workers = 0` | 108.2 s | 39.2 s |
| index size | 73 MB | 79 MB |

**Latency: within a quarter of pgvector, and behind it past the smallest
beam.** The two are level at `ef_search = 16` and Brindle is 16–23% slower from
32 up — 0.69 ms against 0.56 ms at 64. That clears the bar this project set for
a first queryable index, "the same order of magnitude, not necessarily faster
yet", which the interim format's 57.9 ms cold path missed by two. Where the
remaining gap comes from is not measured here; the two obvious candidates are
listed under the asymmetries below.

**Build: ~2.8× slower.** pgvector builds in parallel by default and Brindle is
single-threaded, so comparing defaults compares a three-backend build against a
one-backend one. At matched single-threadedness it is 108.2 s against 39.2 s.
(The serial setting was verified to take effect rather than assumed — an
out-of-band check, not part of either run above: the build shows zero parallel
workers in `pg_stat_activity` where the default run shows two.)

**Index size: Brindle's is about 8% smaller**, 73 MB against 79 MB.

**Recall: Brindle is ahead in this run** — 0.966 against 0.954 at
`ef_search = 64`, and ahead at every point. Read the next section before quoting
that as a result: this pgvector build is the lowest ever observed here.

### Why the pgvector recall figures are one sample and Brindle's are not

Brindle's build takes a fixed RNG seed, and its recall is identical to three
decimals across every run of this benchmark, on both storage formats. pgvector's
build is randomised, and its recall moves between builds. Across fourteen
clustered builds — twelve observed before paged storage, and two during this
re-measurement: the run above, and an earlier run at the default
`shared_buffers` (a buffer setting cannot change what a build produces, and
pgvector's build does not depend on Brindle's storage):

| `ef_search` | Brindle (every run) | pgvector (observed across 14 builds) |
|---|---|---|
| 16 | 0.814 | 0.780 – 0.834 |
| 32 | 0.932 | 0.909 – 0.954 |
| 64 | **0.966** | **0.954 – 0.990** |
| 128 | 0.974 | 0.958 – 0.995 |
| 256 | 0.974 | 0.958 – 0.995 |

**Those are observed minima and maxima over a sample, not bounds**, and this
re-measurement is the latest proof. The previous version of this file published
the twelve-build range with the warning that the next build would escape it; the
run above did, below the old minimum at all five points. The other new build
(0.820, 0.939, 0.974, 0.982, 0.982) landed inside. Expect a future build to
escape this range too.

So the recall gap at `ef_search = 64` runs **from Brindle 0.012 ahead to 0.024
behind**, depending on which pgvector build you draw, and any single-run figure
for pgvector — including the 0.954 in the table above — is one sample rather
than the value.

### The control that makes the fixture point

Both implementations, same uniform fixture, same queries, same ground truth:

| `ef_search` | Brindle | pgvector |
|---|---|---|
| 16 | 0.146 | 0.142 |
| 32 | 0.249 | 0.228 |
| 64 | 0.375 | 0.363 |
| 128 | 0.507 | 0.522 |
| 256 | 0.663 | 0.693 |

A mature implementation scores within about three points of Brindle at every
point on uniform 128-dimensional data. That is the strongest available evidence
that the number measures the dataset and not the index — and it is why the
recall figures in this file should never be quoted without the fixture they
came from. Latency follows the same pattern as the clustered fixture: 1.51 ms
against 1.27 ms at `ef_search = 64`.

Both sides also build ~2× slower on this fixture than on the clustered one
(Brindle 227.8 s against 108.2 s; pgvector 72.9 s serial against 39.2 s):
structure makes neighbour selection converge faster, for both implementations.

### Ways this comparison is still not apples to apples

Recorded because a comparison whose asymmetries are hidden is worse than none.

- **SIMD.** pgvector's Makefile compiles with `-march=native -ftree-vectorize
  -fassociative-math`; Brindle is a plain `cargo build --release` at baseline
  x86-64. pgvector's distance kernels get machine-specific vectorization that
  Brindle's do not. With storage now matched, this is one of the two obvious
  candidates for the latency gap above.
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
  measured separately on the interim format (it is a property of the harness,
  not the index). That is roughly 2% of Brindle's 0.69 ms and 3% of pgvector's
  0.56 ms. It cancels entirely from the paired search-cost table.
- **Warm cache throughout.** Both sides, with `shared_buffers` large enough to
  hold both indexes. A comparison after a restart, or with an index larger than
  memory, would say more about storage and is not in this file.

## Filtered search across selectivity — the differentiator

Everything above is *unfiltered* search, where Brindle has no reason to be
different. This section is the one the project exists for: `ORDER BY embedding
<-> $1 WHERE <predicate>`, as the predicate tightens.

```bash
SHARED_BUFFERS=1GB SELECTIVITY=1 PGVECTOR=1 SHAPE=clustered ROWS=100000 DIMS=128 QUERIES=30 \
  scripts/bench_index.sh
```

> **Paged storage made this section's latency much worse, and the cause is
> known.** Recall is identical to the interim format in every cell — the graph
> and the traversal are unchanged — but a filtered query that has to leave its
> own neighbourhood now costs tens of milliseconds where it cost a few.
> [Why filtered latency regressed](#why-filtered-latency-regressed) has the
> mechanism. Until it is fixed, read the latency columns as the state of `main`,
> not as what the design can do.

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
| 50% | 64 | **0.940** / 1.75 ms | 0.843 / **0.93** | 0.687 / 1.03 | 1.000 / 31.0 |
| 50% | 256 | **0.963** / 3.59 | 0.853 / **1.38** | 0.753 / 1.45 | " |
| 10% | 64 | **0.770** / 36.3 | 0.660 / 6.24 | 0.170 / **1.08** | 1.000 / 18.3 |
| 10% | 256 | **0.877** / 139.0 | 0.687 / 5.94 | 0.203 / **1.81** | " |
| 5% | 64 | **0.693** / 39.3 | 0.653 / 7.70 | 0.113 / **1.12** | 1.000 / 16.5 |
| 5% | 256 | **0.840** / 149.0 | 0.673 / 7.16 | 0.143 / **1.87** | " |
| 1% | 64 | **0.940** / 52.4 | 0.117 / 55.7 | 0.030 / **1.11** | 1.000 / 15.2 |
| 1% | 256 | **0.957** / 209.9 | 0.120 / 55.2 | 0.033 / **1.80** | " |

`exact` is a sequential scan with the index disabled; it has no `ef_search`, so
one figure covers both rows. It is 23–41% faster than in the previous version of
this file because at 1 GB the whole heap stays in shared buffers.

**Recall is still what nobody else reaches; latency no longer is.** At 1%
selectivity Brindle answers at 0.940<!--local,1,64,brindle,recall--> recall in 52.4<!--local,1,64,brindle,ms--> ms. pgvector's
iterative scan reaches 0.117<!--local,1,64,pgv_iter,recall--> in 55.7<!--local,1,64,pgv_iter,ms--> ms — Brindle finds eight times as many of
the true rows in slightly less time. But the exact scan, always correct, takes
15.2<!--local,1,-,exact,ms--> ms, so **at 10%, 5% and 1% a sequential scan is both perfect and faster
than either index**. On the interim format Brindle was about eight times faster
than that scan at 1%; on paged storage it is about three and a half times
slower. That is the regression.

**Where it still wins on both axes.** At 50% correlated Brindle answers at
0.940<!--local,50,64,brindle,recall--> in 1.75<!--local,50,64,brindle,ms--> ms against the exact scan's 31.0<!--local,50,-,exact,ms--> ms, and well above both
pgvector arms on recall — 0.843<!--local,50,64,pgv_iter,recall--> for iterative scan. Half the rows match, so a
typical query starts inside or beside the matching region and seldom needs the
two-hop checks that regressed.

**Post-filtering is the fastest column at every tight point and the least
useful.** 0.033<!--local,1,256,pgv_post,recall--> recall means it found, on average, a third of one of the ten rows
the query asked for. Speed on a wrong answer is not a trade-off.

**Brindle is now the slower index at every correlated point but one** — 1% with
the default beam, 52.4<!--local,1,64,brindle,ms--> ms against 55.7<!--local,1,64,pgv_iter,ms-->. At `ef_search` 256 it costs 139.0<!--local,10,256,brindle,ms--> to
209.9<!--local,1,256,brindle,ms--> ms at the tight end, for recall pgvector does not reach at any budget
measured here.

### Why filtered latency regressed

Recall did not move by a digit between storage formats, so the traversal visits
the same nodes; what changed is the price of looking at one. To keep the walk
moving through rows it cannot return, the traversal checks the predicate on a
node's neighbours and, for neighbours that fail it, on *their* neighbours —
ACORN's two-hop expansion (`docs/FILTERING.md`). At `m = 16` that is up to about
a thousand predicate checks per expanded node. On the interim format a check was
an array lookup in memory. On paged storage it reads the neighbour's element
tuple from its page: a buffer pin, a share lock, the page validation, and a
release. And nothing spares the repeats. The predicate is tested before the
search consults its visited set, and the answer is not kept, so a node met again
is read again; a matching node's first visit reads its page up to four times —
for the predicate, the distance, the deletion flag, and the predicate once more.

Measured out of band with `EXPLAIN (ANALYZE, BUFFERS)` against the database the
run above left behind: a typical 1% correlated query touches **233 419** shared
buffers — about 24 times the whole index, which is about 76 MB by
`pg_relation_size` in the same session — where the same query vector
unfiltered touches **1 492**. Every one is a cache hit; the time is the cost of a
buffer visit multiplied by the number of visits. A query whose vector already
sits inside the matching region rarely needs the two-hop scan. The first query
vector in this set is one, and costs a few milliseconds, which is how a spot
check of one query can miss the regression entirely.

None of this changes which nodes the search visits, so none of the fixes need
change recall. In rising order of effort: consult the visited set before the
predicate; remember each node's predicate result for the life of a scan; read a
node's attributes, vector and deletion flag in one page visit; and keep
attribute values where the traversal already is, so a predicate check needs no
element page at all. None has been built or measured yet.

### pgvector's figure is a range, not a number

pgvector's build is randomised and Brindle's is not — a point this document makes
at length above, and which an earlier draft of *this* section then ignored by
quoting one run as though it were the value.

The harness rebuilds pgvector's index three times at the headline point and
reports each. Across sixteen builds observed in total — eight before paged
storage, and the main build plus three rebuilds in each of the two runs of this
re-measurement — iterative-scan recall at 1% correlated ranges
**0.057 – 0.163**. Brindle's figure at that point is identical in every run. In
the run above the three rebuilds took 54–56 ms.

The recall ratio is therefore somewhere between 6x and 16x depending on which
pgvector build you draw, which is exactly why the ratio is the wrong number to
lead with. The latency ratio, which on the interim format was about 19x in
Brindle's favour, is now about even.

### What pgvector's scan budget actually buys

pgvector's iterative scan is bounded by two settings, and **they bind in
sequence** — which is why two earlier drafts of this section got it wrong from
opposite directions. Measured at 1% correlated, `ef_search` 64, by the harness
itself (`=== what the pgvector scan budget buys ===`):

| mode | `max_scan_tuples` | `scan_mem_multiplier` | recall | p50 |
|---|---|---|---|---|
| relaxed_order | 20 000 (default) | 1 (default) | 0.117 | 55.7 ms |
| relaxed_order | 20 000 | 8 | 0.117 | 55.5 ms |
| relaxed_order | 1 000 000 | 1 | 0.187 | 106.8 ms |
| relaxed_order | 1 000 000 | 8 | **0.800** | 163.0 ms |
| strict_order | 1 000 000 | 8 | 0.137 | 149.6 ms |

**Raising `scan_mem_multiplier` alone changes nothing** — the first two rows of
that table are identical — because `max_scan_tuples` binds first. Raising tuples
alone helps a little; only both together get pgvector near its ceiling. Lifting
either alone is wasted.

So pgvector's best case at 1% correlated is the fourth row above, against
Brindle's 0.940<!--local,1,64,brindle,recall--> at 52.4<!--local,1,64,brindle,ms--> ms — still behind on recall, and about three
times slower. `relaxed_order` is the better mode; `strict_order` at the same open
budget is the last row, and has measured as low as 0.053 on other builds.

### Uncorrelated predicate — where Brindle does *not* win

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | **0.987** / 1.61 ms | 0.977 / **0.92** | 0.977 / 1.03 | 1.000 / 29.8 |
| 50% | 256 | 0.993 / 3.37 | 0.993 / **1.32** | 0.993 / 1.37 | " |
| 10% | 64 | **0.997** / 3.05 | 0.993 / 1.17 | 0.583 / **1.05** | 1.000 / 17.6 |
| 10% | 256 | 0.997 / 9.99 | **1.000** / **1.39** | **1.000** / 1.63 | " |
| 5% | 64 | 0.993 / 4.98 | **1.000** / 1.45 | 0.253 / **1.07** | 1.000 / 16.0 |
| 5% | 256 | 0.993 / 17.3 | **1.000** / **1.53** | 0.967 / 1.74 | " |
| 1% | 64 | 0.893 / 17.4 | **0.967** / 3.47 | 0.033 / **1.09** | 1.000 / 14.8 |
| 1% | 256 | **0.973** / 51.2 | 0.970 / 3.47 | 0.223 / **1.80** | " |

When matching rows are spread through every neighbourhood, iterative scan is
excellent and is the better index here. On recall Brindle wins three of the
eight cells, ties one and loses four: iterative scan is ahead at 1% with the
default beam (0.967<!--spread,1,64,pgv_iter,recall--> against 0.893<!--spread,1,64,brindle,recall-->) and reaches 1.000<!--spread,5,256,pgv_iter,recall--> at the wide beam where
Brindle sits a hair below. On latency Brindle is the slower arm in every cell —
17.4<!--spread,1,64,brindle,ms--> ms against 3.47<!--spread,1,64,pgv_iter,ms--> at 1% — because the regression above applies here too:
at 1% almost every neighbour fails the predicate, so almost every expansion runs
the two-hop checks.

It should lose on recall here. With matches everywhere, pulling more candidates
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
file does not measure, and which the regression above makes large today.

That the curve keeps rising is itself load-bearing. Until recently it did not:
a selective filter fragmented the matching subgraph and traversal explored one
component and stopped, so `ef_search` bought *nothing* past a ceiling around
0.53. Both that and the reach failure are fixed; see `docs/FILTERING.md` § 2(c)
and § 2(d).

### Caveats specific to this comparison

- **`shared_buffers` matters here more than anywhere else in this file.** This
  sweep alternates the engines query by query, so at Postgres's default 128 MB
  Brindle's and pgvector's indexes evict each other. A run at the default put
  pgvector's iterative scan at about 85 ms at 1% correlated and the exact scan at
  about 27 ms — both slower than here, consistent with losing cached pages to
  the other index and the heap. Brindle measured about 53 ms at the default too: its regression is not a
  caching effect, which is how this re-measurement found it.
- **pgvector's index must not spill.** It builds inside `maintenance_work_mem`
  and warns when it does not fit; the first run of this sweep left the default
  and built a degraded graph, which would have flattered Brindle. The harness now
  raises the setting and **fails** if the index still exceeds it.
- The "build parameters" row the harness prints shows `hnsw.iterative_scan` as
  `off`: the scan-budget and rebuild blocks reset it before the report runs. The
  measured `pgv_iter` arm ran at `relaxed_order`, as below.
- `hnsw.iterative_scan = relaxed_order`, which is the better of pgvector's two
  modes here — measured, `strict_order` falls far below `relaxed_order` at an
  open scan budget on this build (the last two rows of the scan-budget table) —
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

- Nothing about **real embeddings**. Synthetic vectors on one machine; public
  datasets with published ground truth are a separate piece of work.
- Nothing about **concurrency**. Single session, single query at a time. Reads
  never block each other or writers, but writes to one index are serialized,
  and no figure here measures what that costs under load.
- Nothing about **cold cache or an index larger than memory**. Everything here
  is warm, and both indexes fit in `shared_buffers`; the first queries after a
  restart pay to read pages from disk.
- No **tuning**. Defaults throughout, deliberately: a baseline optimized against
  is not a baseline.

## Follow-ups this baseline argues for

- **Filtered latency — first.** Paged storage made a typical 1% correlated query
  read about 233 000 cached pages, and Brindle slower than an exact scan under
  a correlated filter below 50% selectivity. The fixes are listed in
  [Why filtered latency regressed](#why-filtered-latency-regressed), cheapest
  first; none needs to change recall, and the selectivity sweep above is the
  measurement to re-run after each.
- **Insert cost.** About 6 ms a row at 32 dimensions, flat in index size —
  against about 0.27 ms a row for the same graph built in memory. The work per
  insert is a graph search, a handful of page writes and their WAL records;
  which of those dominates has not been measured, and should be before anyone
  sizes a fix.
- **The scan's page path.** A warm query went from 0.34 ms to 0.69 ms with paged
  storage, against pgvector's 0.56 ms. Building Brindle with
  `-C target-cpu=native` would size the SIMD share of the gap cheaply; a profile
  of the paged read path would size the rest.
- **Recall plateaus at 0.974 and more budget does not help.** Between
  `ef_search` 128 and 256 recall does not move. That ceiling is build quality,
  not search effort: at `ef_construction = 64` the graph does not contain the
  edges a wider search would need. Raising build parameters is the lever, and
  measuring that trade is not in this baseline's scope.
- **Neighbour selection.** At matched build parameters the recall gap to
  pgvector runs from Brindle 0.012 ahead to 0.024 behind, depending on which of
  pgvector's randomised builds you draw — so whether Brindle's neighbour
  selection costs any recall at all is open. Settling it needs many builds on
  both sides, which means varying Brindle's seed too.
- **`maintenance_work_mem` is ignored by the build.** Not a tuning knob, a
  missing behaviour: the build allocates its graph without bound in backend
  memory.
- **A cold-cache number** — after a restart with the OS cache dropped — is now
  meaningful for both sides, since both read the same kind of pages.
