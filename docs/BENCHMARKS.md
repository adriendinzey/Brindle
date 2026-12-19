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

**Every measurement in this file comes from those two runs**, except sections
that are their own run sets under their own commands, named where they appear:
the filtered-search section near the end and the insert-cost table, measured at
the same commit; and two before-and-after tables, for paged storage and for the
filtered-read fix, whose "before" columns are quoted from earlier versions of
this file. One more run set is quoted only to show what the default buffer size
does: the same four commands with `SHARED_BUFFERS` unset, on `f927423`, before
the filtered-read fix, cited where it appears (the `shared_buffers` notes, and
one pgvector build in the recall-range table). A few figures are deliberately drawn from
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
| Commit | `b697193`, as every run log prints it: this branch before its rebase onto `main` at `3eea154`, which carries the filtered-read fix. The rebase changed no code, so the index measured is `main`'s, with the driver's `SHARED_BUFFERS` setting. Paged storage, on-disk format version 4 |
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
cache: in a run at the default on the code before the filtered-read fix, the
exact scan ran markedly slower than at 1 GB at every selectivity, and so did
pgvector's iterative scan at 1% correlated. Brindle's own figures barely moved,
which is how the filtered-latency regression was found — it was not a caching
effect. 1 GB holds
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
| 1 (control) | 0.20 ms | 0.28 ms | — |
| 16 | 0.37 ms | 0.48 ms | 0.814 |
| 32 | 0.48 ms | 0.59 ms | 0.932 |
| 64 | 0.62 ms | 0.74 ms | 0.966 |
| 128 | 0.79 ms | 0.96 ms | 0.974 |
| 256 | 1.05 ms | 1.22 ms | 0.974 |

Build: **108.3 s**, single-threaded. Index: **73 MB** (heap: 56 MB).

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
| 1 (control) | 0.24 ms | 0.34 ms | — |
| 16 | 0.62 ms | 0.88 ms | 0.146 |
| 32 | 0.95 ms | 1.26 ms | 0.249 |
| 64 | 1.55 ms | 2.09 ms | 0.375 |
| 128 | 2.70 ms | 3.48 ms | 0.507 |
| 256 | 4.86 ms | 6.31 ms | 0.663 |

Build: **231.9 s**. Index: **73 MB**.

This is the second uniform run at this commit. The first, in the same session
straight after the clustered run, had its tail latencies disturbed by other load
on the machine — p95 up to 18.5 ms against a 4.9 ms p50 — and was discarded
whole rather than mixed with this one. Brindle's recall column was identical;
pgvector's, rebuilt at random, differed. This run's log reports a dirty tree:
every uncommitted change during it was to documentation — this file, the
README and the chart — none of which the build reads.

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
| query p50, warm | 0.34 ms | 0.62 ms |
| first query in a newly connected backend | 57.9 ms | no separate cost |
| per-backend memory for the index | ~89 MB decoded copy | none |
| recall@10 | 0.966 | 0.966 |
| index size | 77 MB | 73 MB |
| build | 106.0 s | 108.3 s |

**The warm query got slower, and that is the trade, not a regression to
chase blindly.** The interim format's warm path walked a decoded graph in plain
process memory — no buffer lookups, no locks, nothing to validate. A paged scan
pins and share-locks the pages holding every node it visits, checks what it
reads off them (line-pointer bounds, item lengths, block numbers), and releases
them. The search and the graph are unchanged, so most of the extra ~0.3 ms per
query should be those page visits; the pgrx 0.12 → 0.20 upgrade also landed
between the two measurements and was not measured on its own. What it bought: no 57.9 ms first query per connection, no
~89 MB private copy per backend (a hundred connections no longer hold a hundred
copies), and inserts that no longer rewrite the index. Whether the page path can
be made cheaper is a follow-up below; the comparison with pgvector, which pays
the same kind of cost, says how much room there is.

"No separate cost" for a new backend is a property of the design rather than a
number from this run: there is no per-backend copy left to build. It was not
measured separately.

### Filtered search: the regression, and the fix

Paged storage left filtered recall identical in every cell and made filtered
latency far worse. To keep the walk moving through rows it cannot return, the
traversal checks the predicate on a node's neighbours and, for neighbours that
fail it, on *their* neighbours — ACORN's two-hop expansion
(`docs/FILTERING.md`). On the interim format a check was an array lookup in
memory. On paged storage it reads the neighbour's element tuple from its page: a
buffer pin, a share lock, the page validation, and a release. And nothing
spared the repeats: the predicate was tested before the search consulted its
visited set and the answer was not kept, so a node met again was read again,
and a bridge's neighbour list was re-read — two buffer visits, element then
chunk — from every expansion that reached it.

Measured out of band with `EXPLAIN (ANALYZE, BUFFERS)`, a typical 1% correlated
query touched **233 419** shared buffers, about 24 times the whole index, where
the same query vector unfiltered touched **1 492**. Every one was a cache hit;
the time was the cost of a buffer visit multiplied by the number of visits.

The fix keeps, for the life of one search, every predicate verdict it has
reached and every neighbour list the filtered path has read, and answers the
match-all predicate an unfiltered scan passes without reading the row at all.
It changes nothing about which nodes the search visits or in what order, so
every query returns exactly the rows it did before. The "before" column is the
filtered sweep in the previous version of this file (commit `40bfa63`, same
machine, same command); the "after" column is this file's filtered sweep:

| | before the fix | after |
|---|---|---|
| 1% correlated, `ef_search` 64, p50 | 52.4 ms | 6.71 ms |
| 10% correlated, `ef_search` 64, p50 | 36.3 ms | 3.97 ms |
| 1% correlated, `ef_search` 256, p50 | 209.9 ms | 18.4 ms |
| 1% uncorrelated, `ef_search` 64, p50 | 17.4 ms | 7.46 ms |
| shared buffers, one 1% correlated query | 233 419 | 11 924 |
| shared buffers, the same vector unfiltered | 1 492 | 1 300 |
| Brindle recall@10, all 16 cells of the sweep | the same | the same |

The buffer counts are an out-of-band `EXPLAIN (ANALYZE, BUFFERS)` measurement on
the second query vector, warm, against a database built the same way as the
sweep's: before the fix on the previous run set's database, after it on a copy
rebuilt with the fixed code.

What is left is first reads: each candidate's row, read once to test the
predicate, and each list and vector read once. The interim format's 1% figure
was 3.20 ms, so the fix recovers most of the regression but not all of it, and
under an uncorrelated 1% filter pgvector's iterative scan is still faster. Under
that filter almost every neighbour fails the predicate and nearly every node the
search meets is new, so row reads are most of what is left: an out-of-band
count on the core crate's 10 000-node test graph, averaged over 40 queries,
found about 8 400 row reads per such search against about 1 100 list reads. Keeping attribute values in the
neighbour lists, where the traversal already is, would remove them. That is an
on-disk format change and has not been built.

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
| 16 | +0.17 ms | +0.39 ms |
| 32 | +0.29 ms | +0.71 ms |
| 64 | +0.42 ms | +1.30 ms |
| 128 | +0.60 ms | +2.47 ms |
| 256 | +0.85 ms | +4.63 ms |

**Read these as a scale from one run, not as calibrated per-point values.** On
the interim format, four runs of the clustered measurement disagreed about the
curve's shape; this table is one run, and its shape should not be over-read
either.

Two things are robust. **Search is now most of a query**: at `ef_search = 256`
it is 0.85 of 1.05 ms clustered and 4.63 of 4.86 ms uniform. And **on the
uniform fixture the cost roughly doubles as the budget doubles**, because in 128
uniform dimensions the walk has no gradient to converge on and spends everything
it is given — and still reaches only 0.663 recall.

It would be tidy to say the clustered walk converges early and leaves its
budget unused, and the recall column forbids it: recall climbs 0.814 → 0.966
between `ef_search` 16 and 64, so the search is plainly finding more in that
range. Convergence is a fair description only from 128 to 256, where recall
stops moving.

**The tail is tight now.** The p95 of the same paired deltas is +0.27 to
+1.00 ms clustered, at most about 1.6× the median at any point. On the interim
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
| 2 000 | 3.82 → 7.05 ms | 0.38 → 5.80 ms |
| 8 000 | 10.56 → 6.86 ms | 0.45 → 6.02 ms |
| 20 000 | 25.88 → **6.66 ms** | 0.61 → 5.83 ms |

**Insert cost no longer depends on the size of the index.** Across a tenfold
growth the paged figures stay within 6.66 to 7.05 ms a row, and do not rise,
where the interim format's single-row cost grew with the image it rewrote. At
20 000 rows a single-row insert is already nearly four times cheaper, and the
gap widens with every row added. That is what paged storage was for.

**Inserting rows together no longer amortizes anything.** The interim format
staged a transaction's rows in memory and wrote the image back once, so a row
inserted with 99 others cost a fraction of a millisecond. Paged inserts each do
the full work in place — a graph search, a handful of page writes and their WAL
records — so a row in a batch costs about what a row on its own does — ten to
fifteen times the interim format's batched figure at these sizes. A bulk load is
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
| 16 | 0.37 ms | 0.38 ms | 0.814 | 0.793 |
| 32 | 0.48 ms | 0.44 ms | 0.932 | 0.937 |
| 64 | 0.62 ms | 0.55 ms | 0.966 | 0.986 |
| 128 | 0.79 ms | 0.71 ms | 0.974 | 0.992 |
| 256 | 1.05 ms | 0.95 ms | 0.974 | 0.992 |

| | Brindle | pgvector |
|---|---|---|
| build, parallel (as shipped) | — | 15.4 s |
| build, `max_parallel_maintenance_workers = 0` | 108.3 s | 39.0 s |
| index size | 73 MB | 79 MB |

**Latency: within about an eighth of pgvector, and behind it past the smallest
beam.** The two are level at `ef_search = 16` and Brindle is 9–13% slower from
32 up — 0.62 ms against 0.55 ms at 64. That clears the bar this project set for
a first queryable index, "the same order of magnitude, not necessarily faster
yet", which the interim format's 57.9 ms cold path missed by two. Where the
remaining gap comes from is not measured here; the two obvious candidates are
listed under the asymmetries below.

**Build: ~2.8× slower.** pgvector builds in parallel by default and Brindle is
single-threaded, so comparing defaults compares a three-backend build against a
one-backend one. At matched single-threadedness it is 108.3 s against 39.0 s.
(The serial setting was verified to take effect rather than assumed — an
out-of-band check, not part of either run above: the build shows zero parallel
workers in `pg_stat_activity` where the default run shows two.)

**Index size: Brindle's is about 8% smaller**, 73 MB against 79 MB.

**Recall: pgvector is ahead in this run from `ef_search = 32` up** — 0.986
against 0.966 at 64 — and Brindle only at 16. Read the next section before
quoting that either way: the previous run on paged storage drew the lowest
pgvector build ever observed here, and had Brindle ahead at every point.

### Why the pgvector recall figures are one sample and Brindle's are not

Brindle's build takes a fixed RNG seed, and its recall is identical to three
decimals across every run of this benchmark, on both storage formats. pgvector's
build is randomised, and its recall moves between builds. Across fifteen
clustered builds — twelve observed before paged storage, and three since: the
run above, and two runs on the code before the filtered-read fix — at 1 GB on
`40bfa63`, and at the default `shared_buffers` on `f927423`, which differ only in
the benchmark driver — (neither a buffer setting nor Brindle's
code can change what pgvector's build produces):

| `ef_search` | Brindle (every run) | pgvector (observed across 15 builds) |
|---|---|---|
| 16 | 0.814 | 0.780 – 0.834 |
| 32 | 0.932 | 0.909 – 0.954 |
| 64 | **0.966** | **0.954 – 0.990** |
| 128 | 0.974 | 0.958 – 0.995 |
| 256 | 0.974 | 0.958 – 0.995 |

**Those are observed minima and maxima over a sample, not bounds.** An earlier
version of this file published the twelve-build range with the warning that the
next build would escape it, and the next one did: the 1 GB run on the pre-fix
code (0.780, 0.909, 0.954, 0.958, 0.958) fell below the old minimum at all five
points. The run above (0.793, 0.937, 0.986, 0.992, 0.992) and the default-buffer
run (0.820, 0.939, 0.974, 0.982, 0.982) landed inside. Expect a future build to
escape this range too.

So the recall gap at `ef_search = 64` runs **from Brindle 0.012 ahead to 0.024
behind**, depending on which pgvector build you draw, and any single-run figure
for pgvector — including the 0.986 in the table above — is one sample rather
than the value.

### The control that makes the fixture point

Both implementations, same uniform fixture, same queries, same ground truth:

| `ef_search` | Brindle | pgvector |
|---|---|---|
| 16 | 0.146 | 0.142 |
| 32 | 0.249 | 0.237 |
| 64 | 0.375 | 0.373 |
| 128 | 0.507 | 0.512 |
| 256 | 0.663 | 0.680 |

A mature implementation scores within about two points of Brindle at every
point on uniform 128-dimensional data. That is the strongest available evidence
that the number measures the dataset and not the index — and it is why the
recall figures in this file should never be quoted without the fixture they
came from. Latency follows the same pattern as the clustered fixture: 1.55 ms
against 1.25 ms at `ef_search = 64`.

Both sides also build ~2× slower on this fixture than on the clustered one
(Brindle 231.9 s against 108.3 s; pgvector 79.0 s serial against 39.0 s):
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
  not the index). That is roughly 3% of Brindle's 0.62 ms and of pgvector's
  0.55 ms. It cancels entirely from the paired search-cost table.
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

> **Paged storage first made this section's latency much worse, and a fix has
> since recovered most of it.** Recall is identical to the interim format in
> every cell — the graph and the traversal are unchanged — and the latency below
> is measured with the fix in place.
> [Filtered search: the regression, and the fix](#filtered-search-the-regression-and-the-fix)
> has the mechanism and the before-and-after figures.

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
| 50% | 64 | **0.940** / 1.42 ms | 0.843 / **0.91** | 0.690 / 1.00 | 1.000 / 30.3 |
| 50% | 256 | **0.963** / 2.02 | 0.847 / **1.31** | 0.750 / 1.37 | " |
| 10% | 64 | **0.770** / 3.97 | 0.663 / 5.61 | 0.173 / **1.04** | 1.000 / 17.7 |
| 10% | 256 | **0.877** / 9.57 | 0.687 / 6.06 | 0.200 / **1.70** | " |
| 5% | 64 | **0.693** / 4.34 | 0.627 / 6.10 | 0.117 / **1.01** | 1.000 / 15.9 |
| 5% | 256 | **0.840** / 11.4 | 0.653 / 6.23 | 0.143 / **1.72** | " |
| 1% | 64 | **0.940** / 6.71 | 0.113 / 55.2 | 0.033 / **1.04** | 1.000 / 14.5 |
| 1% | 256 | **0.957** / 18.4 | 0.113 / 55.1 | 0.033 / **1.79** | " |

`exact` is a sequential scan with the index disabled; it has no `ef_search`, so
one figure covers both rows. It is faster than in the interim format's version of
this file because at 1 GB the whole heap stays in shared buffers.

**Recall is what nobody else reaches, and at the default beam it is the faster
index too.** At 1% selectivity Brindle answers at 0.940<!--local,1,64,brindle,recall--> recall in 6.71<!--local,1,64,brindle,ms--> ms.
pgvector's iterative scan reaches 0.113<!--local,1,64,pgv_iter,recall--> in 55.2<!--local,1,64,pgv_iter,ms--> ms — Brindle finds about eight
times as many of the true rows in about an eighth of the time. The exact scan,
always correct, takes 14.5<!--local,1,-,exact,ms--> ms: twice Brindle's latency for the last six
points of recall. At 10% and 5% the picture is the same: Brindle is ahead of
iterative scan on recall and on latency, and faster than the exact scan.

**At 50% iterative scan is faster.** Brindle answers at 0.940<!--local,50,64,brindle,recall--> in
1.42<!--local,50,64,brindle,ms--> ms against iterative scan's 0.843<!--local,50,64,pgv_iter,recall--> in 0.91<!--local,50,64,pgv_iter,ms--> ms; both are far below the exact
scan's 30.3<!--local,50,-,exact,ms--> ms. Half the rows match, so a typical query starts inside or
beside the matching region and seldom needs to bridge.

**Post-filtering is the fastest column at every tight point and the least
useful.** 0.033<!--local,1,256,pgv_post,recall--> recall means it found, on average, a third of one of the ten rows
the query asked for. Speed on a wrong answer is not a trade-off.

**The wide beam is where Brindle still costs more.** At `ef_search` 256 it
takes 9.57<!--local,10,256,brindle,ms--> to 18.4<!--local,1,256,brindle,ms--> ms at the tight end: slower than iterative scan at 10%
and 5%, and at 1% slower than the exact scan, though still well ahead of
iterative scan's 55.1<!--local,1,256,pgv_iter,ms--> ms there.

### pgvector's figure is a range, not a number

pgvector's build is randomised and Brindle's is not — a point this document makes
at length above, and which an earlier draft of *this* section then ignored by
quoting one run as though it were the value.

The harness rebuilds pgvector's index three times at the headline point and
reports each. Across twenty builds observed in total — eight before paged
storage, and the main build plus three rebuilds in each of three runs on paged
storage (the run above, and the pre-fix 1 GB and default-buffer runs on
`40bfa63` and `f927423`) — iterative-scan recall at 1% correlated ranges
**0.057 – 0.163**. Brindle's figure at that point is identical in every run. In
the run above the three rebuilds took 55–56 ms.

The recall ratio is therefore somewhere between 6x and 16x depending on which
pgvector build you draw, which is exactly why the ratio is the wrong number to
lead with. The latency ratio, about 19x in Brindle's favour on the interim
format, fell to about even when paged storage landed and is about 8x again with
the filtered-read fix.

### What pgvector's scan budget actually buys

pgvector's iterative scan is bounded by two settings, and **they bind in
sequence** — which is why two earlier drafts of this section got it wrong from
opposite directions. Measured at 1% correlated, `ef_search` 64, by the harness
itself (`=== what the pgvector scan budget buys ===`):

| mode | `max_scan_tuples` | `scan_mem_multiplier` | recall | p50 |
|---|---|---|---|---|
| relaxed_order | 20 000 (default) | 1 (default) | 0.113 | 54.1 ms |
| relaxed_order | 20 000 | 8 | 0.113 | 54.6 ms |
| relaxed_order | 1 000 000 | 1 | 0.203 | 91.7 ms |
| relaxed_order | 1 000 000 | 8 | **0.870** | 159.0 ms |
| strict_order | 1 000 000 | 8 | 0.230 | 140.5 ms |

**Raising `scan_mem_multiplier` alone changes nothing** — the first two rows of
that table are identical — because `max_scan_tuples` binds first. Raising tuples
alone helps a little; only both together get pgvector near its ceiling. Lifting
either alone is wasted.

So pgvector's best case at 1% correlated is the fourth row above, against
Brindle's 0.940<!--local,1,64,brindle,recall--> at 6.71<!--local,1,64,brindle,ms--> ms — still behind on recall, and more than twenty
times slower. `relaxed_order` is the better mode; `strict_order` at the same open
budget is the last row, and has measured as low as 0.053 on other builds.

### Uncorrelated predicate — where Brindle does *not* win

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | 0.987 / 1.29 ms | 0.987 / **0.91** | 0.987 / 1.04 | 1.000 / 29.1 |
| 50% | 256 | 0.993 / 1.74 | **0.997** / **1.25** | **0.997** / 1.26 | " |
| 10% | 64 | **0.997** / 1.48 | 0.993 / 1.15 | 0.570 / **0.99** | 1.000 / 16.9 |
| 10% | 256 | 0.997 / 4.43 | **1.000** / **1.30** | **1.000** / 1.46 | " |
| 5% | 64 | 0.993 / 2.44 | **1.000** / 1.42 | 0.247 / **1.04** | 1.000 / 15.4 |
| 5% | 256 | 0.993 / 7.53 | **1.000** / **1.41** | 0.960 / 1.66 | " |
| 1% | 64 | 0.893 / 7.46 | **0.963** / 3.06 | 0.030 / **1.05** | 1.000 / 14.3 |
| 1% | 256 | **0.973** / 22.4 | 0.967 / 3.62 | 0.230 / **1.81** | " |

When matching rows are spread through every neighbourhood, iterative scan is
excellent and is the better index here. On recall Brindle wins two of the
eight cells, ties one and loses five: iterative scan is ahead at 1% with the
default beam (0.963<!--spread,1,64,pgv_iter,recall--> against 0.893<!--spread,1,64,brindle,recall-->) and reaches 1.000<!--spread,5,256,pgv_iter,recall--> at the wide beam where
Brindle sits a hair below. On latency Brindle is the slower arm in every cell —
7.46<!--spread,1,64,brindle,ms--> ms against 3.06<!--spread,1,64,pgv_iter,ms--> at 1%. At 1% almost every neighbour fails the
predicate, so almost every expansion runs the two-hop checks, and each new
candidate costs Brindle a read of its element page to test the predicate; see
[the fix](#filtered-search-the-regression-and-the-fix) for what is left.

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
file does not measure.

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
  about 27 ms — both slower than at 1 GB, consistent with losing cached pages to
  the other index and the heap. That run was on the code before the
  filtered-read fix (`f927423`), where Brindle measured about 53 ms at both buffer sizes:
  its regression was not a caching effect, which is how it was found.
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

- **Filtered latency: the rest of the regression.** The filtered-read fix took
  the 1% correlated query from 52.4 ms to 6.71 ms, against 3.20 ms on the
  interim format, and under an uncorrelated 1% filter Brindle is still slower
  than pgvector's iterative scan. Under that filter most of what remains is each
  candidate's row read; keeping attribute values in the neighbour lists would
  remove it, at the price of an on-disk format change. See
  [Filtered search: the regression, and the fix](#filtered-search-the-regression-and-the-fix).
- **Insert cost.** About 6 ms a row at 32 dimensions, flat in index size —
  against about 0.27 ms a row for the same graph built in memory. The work per
  insert is a graph search, a handful of page writes and their WAL records;
  which of those dominates has not been measured, and should be before anyone
  sizes a fix.
- **The scan's page path.** A warm query went from 0.34 ms to 0.62 ms with paged
  storage, against pgvector's 0.55 ms. Building Brindle with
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
