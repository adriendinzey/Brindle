# Brindle — Performance Baseline

The first honest numbers for the index: how long it takes to build, how long a
query takes, and how much of the true answer it finds. They exist so that later
work — durable paged storage, quantization, filtered traversal — has a *before*
to be measured against.

Read the caveats before quoting anything here. Two of the numbers below say
more about the fixture than about Brindle, and one of them looks alarming until
you know why.

> **Every figure below was measured on the interim blob format**, before the
> index moved to paged storage (`docs/STORAGE.md`). Recall should be unaffected
> — a paged index runs the same search over the same graph, and the storage
> tests check that it returns the in-memory graph's results exactly — but
> query latency, insert cost and the per-backend cache discussed below describe
> a storage layer that no longer exists. They are the *before* this file was
> written to provide; the *after* has not been measured yet.

## How to reproduce

```bash
SHAPE=clustered PGVECTOR=1 scripts/bench_index.sh   # clustered + comparison
PGVECTOR=1 scripts/bench_index.sh                   # uniform + comparison
```

**Every measurement in this file comes from those two runs**, except the
filtered-search section near the end, which is its own run set under its own
command (named there) and says so. A few figures are
deliberately drawn from outside them, and each says so where it appears: the
pgvector recall table across repeated builds, which is multi-run by construction
because its subject
is how far a randomised build moves; the run-to-run ranges quoted for build
time and for the paired search-cost medians, which exist precisely to show how
far those move; the plpgsql timing floor of ~0.016 ms; the insert-cost table,
which is its own run set at a narrower vector width, with a before-column from a
pre-change build, and names its own command; and the check that
`max_parallel_maintenance_workers = 0` really took effect, an out-of-band look
at `pg_stat_activity`. No figure is silently carried in from a run this file
does not name.

Each command builds the extension in release mode, starts the worktree's own
Postgres, generates the data, and prints the tables below. Dropping
`PGVECTOR=1` runs the same measurement without the comparison; keeping it needs
pgvector installed into the same PostgreSQL (`make && make install` with
`PG_CONFIG` pointing at the pgrx install). Knobs (`ROWS`, `DIMS`, `QUERIES`,
`K`, `SHAPE`, `PG`) are documented at the top of the script.

That "one run set" rule is not pedantry. An earlier draft of this file quoted
build times and latencies from three different runs under a single commit
stamp, and the figures contradicted each other — the same configuration
appeared as 110.6 s, 112.6 s and 113.6 s in three places, and a p50 appeared as
both 85.1 ms and 86.6 ms. Every measurement below comes from the two runs named
above, and the handful of figures that do not are labelled where they appear.

Nothing here runs in CI. Timing on a shared runner is noise, and no number in
this file should ever gate a merge.

## What was measured

| | |
|---|---|
| Commit | `ecbc16c` — later commits moved where the cached copy lives without changing what a warm scan does (a hash lookup either way) or what a cold one costs |
| Machine | Intel i7-9700K @ 3.6 GHz, 8 cores, 15 GB RAM, WSL2 (kernel 6.18) |
| PostgreSQL | 17.10, pgrx-managed, default `postgresql.conf` |
| Build | `cargo build --release`, no `target-cpu` flag (baseline x86-64) |
| Dataset | 100 000 rows × 128 dimensions |
| Queries | 100 query vectors per `ef_search` point, k = 10 |
| Index params | defaults: `m = 16`, `ef_construction = 64` |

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
| 1 (control) | 0.15 ms | 0.25 ms | — |
| 16 | 0.23 ms | 0.30 ms | 0.814 |
| 32 | 0.27 ms | 0.46 ms | 0.932 |
| 64 | 0.34 ms | 0.48 ms | 0.966 |
| 128 | 0.44 ms | 0.57 ms | 0.974 |
| 256 | 0.56 ms | 0.83 ms | 0.974 |

**These are warm figures, and the distinction now matters.** A backend keeps one
decoded copy of the index, so the first scan pays to read and decode it and the
sweep's 600 queries are answered from that copy. A backend that has just
connected, or one whose copy a writer invalidated, pays **57.9 ms** (p95
65.7 ms) — measured in the same run, and unchanged by any of this. Before the
cache, every query paid it.

Build: **106.0 s**, observed 106–116 s across runs on this machine — read
it as "under two minutes", not to the tenth. Index: **77 MB** (heap: 56 MB).

Recall reproduces to three decimals on every run — the build takes a fixed RNG
seed, and this column has been identical across three separate measurement
runs. Latency moves a percent or two between runs, which is why it is quoted to
the nearest tenth and no further, and why the search-cost table below is
measured as a paired difference rather than read off this one.

### Uniform fixture — the worst case, and a lesson

Every component independent and uniform.

| `ef_search` | p50 | p95 | recall@10 |
|---|---|---|---|
| 1 (control) | 0.17 ms | 0.25 ms | — |
| 16 | 0.35 ms | 0.48 ms | 0.146 |
| 32 | 0.46 ms | 0.61 ms | 0.249 |
| 64 | 0.75 ms | 0.91 ms | 0.375 |
| 128 | 1.27 ms | 1.56 ms | 0.507 |
| 256 | 2.22 ms | 2.66 ms | 0.663 |

Warm, as above; cold is **59.0 ms** (p95 69.4 ms).

Build: **224.9 s**. Index: **77 MB**.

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

## What changed since the first baseline

The first version of this file measured 82–83 ms per clustered query. The graph
was then stored as one `Vec` per node's vector plus one per node per layer of
neighbors — roughly 400 000 allocations rebuilt on every scan, because a scan
decodes the whole graph before it can walk it. Storing it flat (one buffer
strided by `dim`, neighbor lists in fixed-width slots) is where the latency win
comes from: decoding a 100k × 128 graph goes from 43.9 ms to 28.3 ms, measured
through the same bench on both shapes. A second change stopped assembling the
whole 80 MB blob before decoding, reading the pages in place instead — which
also removed a second copy of every page on the way out.

**Recall did not move by a digit through either change**, which is the point: the
graph is identical, only its representation and its route into memory changed.

An earlier draft of this section claimed the flat layout *alone* made the tail
nearly twice as bad and that the page-streaming change repaired it. **That does
not reproduce** — repeated runs of the intermediate commit put its p95 in line
with the finished branch, and the single measurement behind the claim was an
outlier this file had no business publishing under its own rule about single
runs. What the streaming change is worth is not latency: it removes an 80 MB
allocation from every scan, which is peak backend memory rather than wall clock,
and it is the page-at-a-time shape paged storage needs.

Absolute latency on this machine also moves several percent between sessions —
the same `main` commit measured 82–83 ms here and 92–93 ms in an independent
reviewer's run — so compare figures within a run set, never across them.

**A backend now keeps one decoded copy of the index**, so that ~60 ms is paid
once per backend rather than once per query, and a warm query costs 0.34 ms.
Read the rest of this file with that split in mind: the tables are warm, and the
cold figure beside them is what the first scan in a backend still costs.

The conclusion the first baseline drew is unchanged, only relocated. The whole
index is still read and decoded to answer a query that has no copy to hand — the
cache moves when that happens, not whether. It is also **per backend**, bounded
by `brindle.cache_max_mb` and invisible to every other connection, where paged
storage would put the same working set in the buffer manager once for the whole
server. Trading memory nobody can share for latency is a good trade at one
connection and a worse one at a hundred. How that splits between reading
10 000 pages through the buffer manager and this file's own decode has not been
measured, and should be before anyone sizes the work to remove it.

## What the search itself costs

Total latency cannot answer this. The clustered sweep spans well under a
millisecond of p50 (the uniform one, 2.8 ms) against run-to-run drift of a
couple of milliseconds either way, so comparing p50 columns across `ef_search`
points reads noise — in an earlier draft it read *negative*, reporting the
control as slower than the widest search, which is how the mistake was caught.

The measurement that works pairs each query against **its own** timing at
`ef_search = 1`, so the fixed per-scan cost cancels, and interleaves the sweep
points inside the query loop so no point gets a colder cache than another. A
warm-up of five real queries runs first; the plan guard uses `EXPLAIN` without
`ANALYZE` and therefore executes nothing.

Median extra milliseconds over that same query's `ef_search = 1`:

| `ef_search` | clustered | uniform |
|---|---|---|
| 16 | +0.08 ms | +0.17 ms |
| 32 | +0.12 ms | +0.30 ms |
| 64 | +0.19 ms | +0.57 ms |
| 128 | +0.28 ms | +1.09 ms |
| 256 | +0.41 ms | +2.04 ms |

**Read these as a scale, not as calibrated per-point values, and do not read
the per-point shape at all.** Pairing removes the fixed cost, which is what
makes a sub-millisecond signal visible; a few tenths of a millisecond of
run-to-run movement survive it. Four runs of this same clustered measurement
gave +0.91, +0.36, +0.55 and +0.59 ms at `ef_search = 256` — one flat across the
sweep, three rising. Any story told about the clustered curve's shape is a story
about which run got written down.

Two things do reproduce. **On the clustered fixture every median point is under
a millisecond**, across all four runs — the p95 is a different story, below.
**On the uniform fixture the cost grows with the budget** — roughly doubling as
the budget doubles, out to +2.47 ms — because in 128 uniform dimensions the
walk has no gradient to converge on and spends everything it is given, and
still reaches only 0.663 recall.

It would be tidy to say the clustered walk converges early and leaves its
budget unused, and the recall column forbids it: recall climbs 0.814 → 0.966
between `ef_search` 16 and 64, so the search is plainly finding more in that
range, not coasting. Convergence is a fair description only from 128 to 256,
where recall stops moving. Below that, the honest statement is narrower — the
extra work is real but small.

The conclusion needs none of that detail: at the widest budget measured, search
is now **most of a warm query** — 0.41 of 0.56 ms clustered, 2.04 of 2.22 ms
uniform. That is the shape a query should have, and it is what was hidden while
every scan first rebuilt the index.

What has not gone anywhere is the ~58 ms a scan costs with no copy to hand. It
is off the warm path, not out of the system: it is paid by every newly connected
backend and again whenever a writer invalidates a copy. That remains the case
for paged storage (`docs/STORAGE.md`), which removes it for everyone rather than
for whoever has queried recently.

One caveat the medians hide: the same table's p95 paired deltas run 3–16 ms,
many times the median. The "1% of a query" figure is a statement about the
median query, and the tail is worse.

## What an insert costs

Every write rewrites the whole stored image, so an insert's cost tracks the size
of the index rather than the size of the row. A transaction's inserts are now
applied to a graph held in memory and written back once when it ends, which
helps entirely according to how they arrive.

```bash
# DIMS=32 because that is what the table below reports; the driver's default is
# 128, and the sweep knobs keep it from running the full 100k baseline first.
INSERTS=1 DIMS=32 ROWS=2000 QUERIES=5 scripts/bench_index.sh
```

Per row, at 32 dimensions, before and after that change:

| rows in index | one row per statement | 100 rows in one statement |
|---|---|---|
| 2 000 | 4.43 → 3.82 ms | 2.81 → **0.38 ms** |
| 8 000 | 13.27 → 10.56 ms | 11.79 → **0.45 ms** |
| 20 000 | 24.55 → 25.88 ms | 25.53 → **0.61 ms** |

**A row inserted with others got 7× to 42× cheaper, and the gap widens with the
index** — that is the quadratic becoming linear. It is amortization rather than
elimination: the write-back still costs what it costs, but once per statement
instead of once per row, so the per-row figure grows with the index divided by
the batch. A larger batch is cheaper per row; a batch of one is no batch at all.

**A row inserted on its own did not get cheaper.** 24.55 → 25.88 ms at 20 000
rows is a wash — repeat runs of that column land anywhere between 23.9 and 25.9
ms, so neither direction means anything — and the smaller sizes differ by less
than the noise between runs. Only the bulk column is emphasised above for that
reason.
A single-row `INSERT` is its own transaction, so there is nothing to batch with
and it rewrites the image exactly as before. Not rewriting the whole image per
row is paged storage, and stays with that work.

An earlier version of this section claimed single-row insert had improved eight-
fold. It had not: the measurement timed the staging and not the write-back,
because the whole thing ran inside one transaction that never committed, and a
transaction's rows are written when it ends. The harness commits each shape now,
which is why these numbers are larger than the ones they replace and why the
single-row column no longer shows a win. The fixtures are small because the
pre-change behaviour is quadratic in the fixture and a realistic size takes
longer to measure than anyone will wait.

## Comparison with pgvector

pgvector 0.8.0, built against the same PostgreSQL, indexing **the same rows**,
answering **the same queries**, scored against **the same ground truth**, at
matched `m = 16` and `ef_construction = 64`.

### Clustered fixture

Both sides warmed and interleaved the same way. That matters: an earlier draft
measured pgvector with the block sweep this file calls invalid on the Brindle
side, which makes a comparison partly a comparison of protocols.

| `ef_search` | Brindle p50 | pgvector p50 | Brindle recall | pgvector recall |
|---|---|---|---|---|
| 16 | 0.23 ms | 0.50 ms | 0.814 | 0.825 |
| 32 | 0.27 ms | 0.49 ms | 0.932 | 0.940 |
| 64 | 0.34 ms | 0.60 ms | 0.966 | 0.978 |
| 128 | 0.44 ms | 0.79 ms | 0.974 | 0.985 |
| 256 | 0.56 ms | 1.07 ms | 0.974 | 0.985 |

| | Brindle | pgvector |
|---|---|---|
| build, parallel (as shipped) | — | 17.0 s |
| build, `max_parallel_maintenance_workers = 0` | 106.0 s | 39.2 s |
| index size | 77 MB | 79 MB |

**Latency: it depends entirely on which path you are on.** On the warm path
Brindle is now **faster**: 0.34 ms against 0.60 ms at
`ef_search = 64`, and ahead at every sweep point. Both sides are answering from
memory, so this is a fair comparison of like with like — with one asymmetry that
belongs in the headline rather than a footnote. **pgvector's working set is in
the shared buffer cache, sized once for the server; Brindle's is a private copy
per backend**, about 89 MB of graph for this index — and a backend's resident
size after warming it is nearer 143 MB, since the allocator holds on to what the
decode passed through. Brindle is faster here partly by
spending memory pgvector does not.

Cold, Brindle is 57.9 ms against the same 0.60 ms — **96× slower**. Which figure
is the real one depends entirely on whether your connections are long-lived.
The bar this project set itself for a first queryable index was "the same order
of magnitude, not necessarily faster yet", and this misses it by two.

**Build: ~2.75× slower, not ~6.5×.** pgvector builds in parallel by default and
Brindle is single-threaded, so comparing defaults compares a three-backend
build against a one-backend one. At matched single-threadedness it is 106.0 s
against 39.2 s. (The serial setting was verified to take effect rather than
assumed — an out-of-band check, not part of either run above: the build shows
zero parallel workers in `pg_stat_activity` where the default run shows two.)

**Recall is within about a point** — 0.966 against 0.978 at `ef_search = 64` in
this run. Read the next section before quoting that gap as a value.

### Why the pgvector recall figures are one sample and Brindle's are not

Brindle's build takes a fixed RNG seed, and its recall is identical to three
decimals across every run of this benchmark. pgvector's build is randomised,
and its recall moves between builds. Across the twelve clustered builds run
during this work:

| `ef_search` | Brindle (every run) | pgvector (observed across 12 builds) |
|---|---|---|
| 16 | 0.814 | 0.797 – 0.834 |
| 32 | 0.932 | 0.922 – 0.954 |
| 64 | **0.966** | **0.969 – 0.990** |
| 128 | 0.974 | 0.976 – 0.995 |
| 256 | 0.974 | 0.976 – 0.995 |

**Those are observed minima and maxima over a sample, not bounds.** The
distinction is not theoretical, and it keeps happening: a six-build range
published in an earlier draft was escaped by the seventh build at one point, by
the eighth at three of five, and by the tenth — an independent reviewer's — at
two of five, which is why the low ends above moved again. Expect the next build
to fall outside this range too.

So the recall gap at `ef_search = 64` is somewhere around **0.003 to 0.024**,
and any single-run figure for pgvector — including the 0.978 in the table above
— is one sample rather than the value. An earlier version of this document
quoted the flattering end of that range as though it were the result.

### The control that makes the fixture point

Both implementations, same uniform fixture, same queries, same ground truth:

| `ef_search` | Brindle | pgvector |
|---|---|---|
| 16 | 0.146 | 0.151 |
| 32 | 0.249 | 0.235 |
| 64 | 0.375 | 0.352 |
| 128 | 0.507 | 0.503 |
| 256 | 0.663 | 0.675 |

A mature implementation scores the same 0.15 as Brindle does on uniform 128-
dimensional data. That is the strongest available evidence that the number
measures the dataset and not the index — and it is why the recall figures in
this file should never be quoted without the fixture they came from.

Both sides also build ~2× slower on this fixture than on the clustered one
(Brindle 224.9 s against 106.0 s; pgvector 77.1 s serial against 39.2 s):
structure makes neighbour selection converge faster, for both implementations.

### Ways this comparison is still not apples to apples

Recorded because a comparison whose asymmetries are hidden is worse than none.

- **SIMD.** pgvector's Makefile compiles with `-march=native -ftree-vectorize
  -fassociative-math`; Brindle is a plain `cargo build --release` at baseline
  x86-64. pgvector's distance kernels get machine-specific vectorization that
  Brindle's do not — which flatters pgvector on distance computation, though
  given the storage finding above, that is not where Brindle's time goes.
- **`maintenance_work_mem`.** pgvector builds inside it and warned it had spilled
  at the default, so its builds here were given 2 GB. That affects graph quality,
  not just build speed, so it moves the recall column too. Brindle ignores the
  setting entirely and allocates in backend memory — a defect on Brindle's side,
  not an advantage.
- **Harness overhead.** The plpgsql timing loop has a floor of about 0.016 ms,
  measured separately from the two runs above. That is roughly 5% of Brindle's
  0.34 ms and 3% of pgvector's 0.60 ms, so the warm comparison above is if
  anything conservative. (It cancels entirely from
  the paired search-cost table, which is one more reason to prefer it.)
- **Warm cache throughout.** Both sides. A cold-cache comparison would be more
  informative about storage, and becomes meaningful once Brindle's is paged.

## Filtered search across selectivity — the differentiator

Everything above is *unfiltered* search, where Brindle has no reason to be
different. This section is the one the project exists for: `ORDER BY embedding
<-> $1 WHERE <predicate>`, as the predicate tightens.

```bash
SELECTIVITY=1 PGVECTOR=1 SHAPE=clustered ROWS=100000 DIMS=128 QUERIES=30 \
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
| 50% | 64 | **0.940** / **0.88 ms** | 0.810 / 0.95 | 0.660 / 0.97 | 1.000 / 40.1 |
| 50% | 256 | **0.963** / **1.05** | 0.853 / 1.32 | 0.760 / 1.32 | " |
| 10% | 64 | **0.770** / 2.26 | 0.687 / 5.85 | 0.193 / **0.99** | 1.000 / 28.9 |
| 10% | 256 | **0.877** / 6.82 | 0.730 / **5.61** | 0.200 / 1.68 | " |
| 5% | 64 | **0.693** / 2.31 | 0.607 / 6.10 | 0.120 / **0.96** | 1.000 / 27.3 |
| 5% | 256 | **0.840** / 7.50 | 0.633 / **6.75** | 0.143 / 1.74 | " |
| 1% | 64 | **0.940** / 3.20 | 0.117 / 60.0 | 0.030 / **1.01** | 1.000 / 25.9 |
| 1% | 256 | **0.957** / 11.1 | 0.120 / 55.3 | 0.033 / **1.81** | " |

`exact` is a sequential scan with the index disabled; it has no `ef_search`, so
one figure covers both rows.

**The result is recall nobody else reaches, at a fraction of the cost of the
only other thing that reaches it.** At 1% selectivity Brindle answers at 0.940<!--local,1,64,brindle,recall-->
recall in 3.20<!--local,1,64,brindle,ms--> ms. pgvector's iterative scan reaches 0.117<!--local,1,64,pgv_iter,recall--> in
60.0<!--local,1,64,pgv_iter,ms--> ms. And the exact scan — always correct — takes 25.9<!--local,1,-,exact,ms--> ms, so
**at the tight end a plain sequential scan beats pgvector's iterative scan on
both axes at once**, and the real competition for Brindle is brute force rather
than the ANN index.

Brindle is about eight times faster than that exact scan at 1% selectivity and
about three and a half times at 5% with a wide beam, at 0.940<!--local,1,64,brindle,recall--> and
0.840<!--local,5,256,brindle,recall--> of its recall. That is the trade this index offers: a stated recall
loss for most of an order of magnitude in latency. Measuring only against
iterative scan would be picking the weaker opponent.

**Post-filtering is the fastest column at every tight point and the least
useful.** 0.033<!--local,1,256,pgv_post,recall--> recall means it found, on average, a third of one of the ten rows
the query asked for. Speed on a wrong answer is not a trade-off.

**Where Brindle costs more.** At `ef_search` 256 and 5–10% selectivity it is
slower than iterative scan — 7.50<!--local,5,256,brindle,ms--> ms against 6.75<!--local,5,256,pgv_iter,ms--> at 5% — for better recall. And
post-filtering is cheaper than Brindle at every *tight* point: if a filter keeps
one row in ten and 0.193<!--local,10,64,pgv_post,recall--> recall is acceptable, the naive approach is the cheap
answer. It is not cheaper everywhere — at 50% and `ef_search` 256 Brindle is the
faster arm, 1.05<!--local,50,256,brindle,ms--> ms against 1.32<!--local,50,256,pgv_iter,ms-->.

### pgvector's figure is a range, not a number

pgvector's build is randomised and Brindle's is not — a point this document makes
at length above, and which an earlier draft of *this* section then ignored by
quoting one run as though it were the value.

The harness now rebuilds pgvector's index three times at the headline point and
reports each. Across eight builds observed in total: iterative-scan recall at 1% correlated
ranges **0.057 – 0.163**, median latency 55–71 ms. Brindle's figure at that
point is identical in every run.

The recall ratio is therefore somewhere between 6x and 16x depending on which
pgvector build you draw, which is exactly why the ratio is the wrong number to
lead with. The latency ratio, about 19x, barely moves.

### What pgvector's scan budget actually buys

pgvector's iterative scan is bounded by two settings, and **they bind in
sequence** — which is why both previous drafts of this section got it wrong from
opposite directions. Measured at 1% correlated, `ef_search` 64, by the harness
itself (`=== what the pgvector scan budget buys ===`):

| mode | `max_scan_tuples` | `scan_mem_multiplier` | recall | p50 |
|---|---|---|---|---|
| relaxed_order | 20 000 (default) | 1 (default) | 0.117 | 67.6 ms |
| relaxed_order | 20 000 | 8 | 0.117 | 67.3 ms |
| relaxed_order | 1 000 000 | 1 | 0.273 | 109.9 ms |
| relaxed_order | 1 000 000 | 8 | **0.773** | 140.3 ms |
| strict_order | 1 000 000 | 8 | 0.183 | 140.1 ms |

**Raising `scan_mem_multiplier` alone changes nothing** — the first two rows of
that table are identical — because `max_scan_tuples` binds first. Raising tuples
alone helps a little; only both together get pgvector near its ceiling. An
earlier draft of this section blamed the first setting and a later one blamed the
second. Lifting either alone is wasted.

So pgvector's best case at 1% correlated is the fourth row above, against
Brindle's 0.940<!--local,1,64,brindle,recall--> at 3.20<!--local,1,64,brindle,ms--> ms — still behind on recall, and more than
forty times slower. `relaxed_order` is the better mode; `strict_order` at the
same open budget is the last row, and has measured as low as 0.053 on other
builds.

This section is now emitted by the harness. It is the one part of this write-up
the documented command did not regenerate, and it was wrong in two consecutive
drafts as a direct result.

### Uncorrelated predicate — where Brindle does *not* win

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | **0.987** / **0.72 ms** | 0.953 / 0.89 | 0.953 / 1.12 | 1.000 / 39.3 |
| 50% | 256 | 0.993 / **0.84** | **1.000** / 1.24 | **1.000** / 1.28 | " |
| 10% | 64 | **0.997** / **0.66** | 0.960 / 1.16 | 0.560 / 0.95 | 1.000 / 27.8 |
| 10% | 256 | 0.997 / **1.26** | **1.000** / 1.30 | **1.000** / 1.38 | " |
| 5% | 64 | 0.993 / **0.83** | 0.973 / 1.47 | 0.240 / 0.98 | 1.000 / 26.5 |
| 5% | 256 | 0.993 / 1.80 | **1.000** / **1.42** | 0.957 / 1.47 | " |
| 1% | 64 | 0.893 / 1.93 | **0.953** / 3.54 | 0.033 / **1.01** | 1.000 / 25.7 |
| 1% | 256 | **0.973** / 4.06 | 0.967 / **3.68** | 0.217 / 1.75 | " |

When matching rows are spread through every neighbourhood, iterative scan is
excellent and the two indexes are hard to separate: against it Brindle wins four
of the eight cells above and loses four. It is ahead at the default `ef_search`
at 10%, 5% and 50%; iterative scan is ahead at 1% with the default beam
(0.953<!--spread,1,64,pgv_iter,recall--> against 0.893<!--spread,1,64,brindle,recall-->) and reaches 1.000<!--spread,5,256,pgv_iter,recall--> at the wide beam where
Brindle sits a hair below. Brindle is also the slower arm at 1% with a wide beam,
4.06<!--spread,1,256,brindle,ms--> ms against 3.68<!--spread,1,256,pgv_iter,ms-->, and at 5% with a wide beam.

An earlier draft of this paragraph said Brindle "loses more of this table than it
wins". That was true of an earlier run and was left behind when the table was
refreshed; on these numbers it is even. The differences are small in both
directions and mostly say the two indexes are equally good at an easy problem.

It should be even here. With matches everywhere, pulling more candidates finds
them, and there is nothing for predicate-aware traversal to be clever about.
Brindle's advantage is about *reaching* matching rows that are somewhere else;
where they are not somewhere else, it has none to offer, and this table is what
that looks like.

### Recall is not flat in selectivity, and the shape is not a defect

Brindle's correlated recall in the table above is not monotonic in selectivity:
it dips in the middle and recovers at the tight end. The dip in the middle is a **budget** effect, not a
regime where something breaks — more budget converts into recall at every point:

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
exact answer by `ef_search` 4096, as the ladder above shows.

That the curve keeps rising is itself load-bearing. Until recently it did not:
a selective filter fragmented the matching subgraph and traversal explored one
component and stopped, so `ef_search` bought *nothing* past a ceiling around
0.53. Both that and the reach failure are fixed; see `docs/FILTERING.md` § 2(c)
and § 2(d).

### Caveats specific to this comparison

- **pgvector's index must not spill.** It builds inside `maintenance_work_mem`
  and warns when it does not fit; the first run of this sweep left the default
  and built a degraded graph, which would have flattered Brindle. The harness now
  raises the setting and **fails** if the index still exceeds it.
- The "build parameters" row the harness prints shows `hnsw.iterative_scan` as
  `off`: the scan-budget and rebuild blocks reset it before the report runs. The
  measured `pgv_iter` arm ran at `relaxed_order`, as below.
- `hnsw.iterative_scan = relaxed_order`, which is the better of pgvector's two
  modes here — measured, `strict_order` reaches 0.183 against `relaxed_order`'s
  0.773 at an open scan budget on this build — with `hnsw.ef_search` 64, above pgvector's own
  default of 40. Scan-budget settings are at their defaults in the tables above,
  and their effect is measured by the harness rather than asserted.
- **`brindle.ef_search` and `hnsw.ef_search` do not budget the same thing.**
  Brindle's is spent on *matching* nodes alone; pgvector's counts every candidate
  it considers. Equal numeric `ef` is therefore not equal work, and the recall
  columns should not be read as "same budget, different recall". The latency
  columns are what make the work comparable, which is why they are printed beside
  every recall figure rather than in a separate table.
- **Warm, and that matters more here than in the unfiltered tables.** These are
  warm figures, as everywhere in this document — but this section's headline is
  that Brindle beats a 26 ms exact scan by 8x, and a *freshly connected* backend
  pays about 58 ms to decode the index before its first query (see the cold
  figures further up). For a connection that issues one filtered query and goes
  away, scanning the table is the faster answer. The comparison above is a
  long-lived connection's; paged storage is what would make it everyone's.
- 30 query vectors per point, one connection, warm. Latency moves between runs:
  a percent or two on the larger figures, and up to about 12% on the sub-2 ms
  cells, where a tenth of a millisecond is a large share of the total; recall is deterministic on Brindle's side and moves on
  pgvector's, whose build is randomised (see the note further up).
- The same `-march=native` and per-backend-memory asymmetries described in the
  unfiltered comparison apply here unchanged.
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
- Nothing about **filtered search**, which is Brindle's actual differentiator,
  and which has its own selectivity benchmark ahead of it.
- Nothing about **concurrency**. Single session, single query at a time.
- Nothing about **cold cache**. Everything here is warm; the first query after a
  restart pays more.
- No **tuning**. Defaults throughout, deliberately: a baseline optimized against
  is not a baseline.

## Follow-ups this baseline argues for

- **Paged storage** is now quantified rather than asserted: reading and decoding
  the index is the whole of a *cold* scan at ~58 ms, which a per-backend cache
  moves off the warm path without removing — and which paged storage would
  remove for the whole server rather than per connection.
- **Recall plateaus at 0.974 and more budget does not help.** Between
  `ef_search` 128 and 256 recall does not move. That ceiling is build quality,
  not search effort: at `ef_construction = 64` the graph does not contain the
  edges a wider search would need. Raising build parameters is the lever, and
  measuring that trade is not in this baseline's scope.
- **Neighbour selection** costs somewhere between 0.003 and 0.024 of recall at
  matched build parameters — a range, because pgvector's randomised build moves
  between runs. Worth its own investigation, sized honestly.
- **`maintenance_work_mem` is ignored by the build.** Not a tuning knob, a
  missing behaviour: the build allocates without bound in backend memory.
- **A cold-cache number** would be more honest than these warm ones for the
  storage comparison, and impossible to fake once storage is paged.
