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
thrown away. These were made in one evening, on eight cores of which one or two were
busy with something else.

Nothing here runs in CI. Timing on a shared runner is noise, and no number in
this file should ever gate a merge.

## What was measured

| | |
|---|---|
| Version | 0.5.0. Build times are of 0.5.1, which [prunes with less work](#what-a-build-remembers) and builds the same index |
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
| 1 (control) | 0.14 ms | 0.25 ms | — |
| 16 | 0.30 ms | 0.56 ms | 0.838 |
| 32 | 0.37 ms | 0.64 ms | 0.956 |
| 64 | 0.50 ms | 0.90 ms | 0.993 |
| 128 | 0.65 ms | 1.19 ms | 1.000 |
| 256 | 0.88 ms | 1.74 ms | 1.000 |

Build: **8.8 s** at the default settings, which let two threads help the backend's
own (the middle of six runs), and 20.2 s without them (the mean of two). Index: **73 MB** (heap: 56 MB).

Every query reads the index through the shared buffer cache. The table is warm in
the ordinary Postgres sense: the index fits in `shared_buffers` and the sweep runs
after a warm-up. Each search is timed with its plan already made for the setting it runs
at: a change of `brindle.ef_search` makes Postgres plan again, which costs about 0.05 ms
once. A query after a server restart, before the pages are cached,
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
| 1 (control) | 0.16 ms | 0.24 ms | — |
| 16 | 0.46 ms | 0.71 ms | 0.140 |
| 32 | 0.70 ms | 1.07 ms | 0.222 |
| 64 | 1.19 ms | 1.86 ms | 0.361 |
| 128 | 2.21 ms | 3.36 ms | 0.517 |
| 256 | 4.20 ms | 5.28 ms | 0.672 |

Build: **18.7 s** at the default settings, 49.9 s on one thread. Index: **73 MB**.

Recall of 0.14 looks like a broken index. It isn't. In 128 uniform dimensions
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
0.002 at `ef_search` 16, 64 and 256. The same goes for the points this table lost when
searches began to explore [two ways down](#two-ways-down-instead-of-one) (0.162 to 0.140
at 16): over six other sets of 100 000 uniform vectors no point fell by more than chance.
The clustered fixture is not generated that way and is the same everywhere.

## What changed since 0.1.0

Four things since 0.2.0 are described below the table: reading each row once, the
parallel build, what a build remembers, and two ways down instead of one. The table itself compares the released 0.1.0 with the code that became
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
| 100 000 rows, clustered | 20.2 s | **8.8 s** | 2.3× |
| 100 000 rows, uniform | 49.9 s | **18.7 s** | 2.7× |
| SIFT1M | 532 s | **204 s** | 2.6× |

With helpers, the generated rows are the middle of six builds and SIFT1M is the mean of two.
On one thread they are the mean of two, and SIFT1M was built once.

**Every build of the same rows gives the same index,** byte for byte. In 0.4.0 one without
helpers still linked rows one at a time, as 0.3.0 did, and its index found less: recall at
`ef_search` 64 was 0.966 instead of 0.993 on the clustered fixture
([not by luck](#how-much-recall-depends-on-the-build)) and 0.332 instead of 0.369 on the
uniform one. On SIFT1M it was the same.

**Why batches find more.** Above the bottom layer a search followed a single node, and
on clustered rows it sometimes ended in the wrong cluster. A row placed by such a search is
linked to nothing near it. A batch also compares its rows with each other, which gives
most of them a way back. Of 100 000 clustered rows, 47 to 61 had no neighbor in their own
cluster when linked one at a time, and 7 to 15 with batches (five seeds, outside
Postgres). With that comparison turned off, batches found no more than single rows did.
The next section is about the search itself.

**What batches cost without helpers.** 0.4.0 and the code that became 0.5.0 took turns on
the same tables, twice each on the generated rows and once on SIFT1M:

| | 0.4.0 | 0.5.0 |
|---|---|---|
| clustered, one thread | 34.4 – 35.7 s | 34.2 – 35.4 s |
| clustered, two helpers | 15.1 – 15.9 s | **13.3 – 13.5 s** |
| uniform, one thread | 78.7 – 80.2 s | **65.8 – 68.4 s** |
| uniform, two helpers | 21.5 – 23.1 s | 22.6 – 22.8 s |
| SIFT1M, one thread | **763 s** | 816 s |
| SIFT1M, two helpers | 266 s | 256 s |

So a million rows took 7% longer on one thread, for an index that finds the same there.
That was the price of a setting not deciding what an index finds, and only a server with
parallelism turned off paid it. The next section more than makes up for it. The two
one-thread builds of SIFT1M ran side by side.
Build times here move by up to a fifth from one day to another, pgvector's too, so
compare figures within a table and not between them.

Batches save work as well as adding some. A row that many new ones link to has its list
pruned once for the whole batch, and lists that need the same vectors are pruned one
after another, while those are still in the processor's cache.

**One kind of search got slower with batches.** Both graphs were compared with the queries
taking turns, unfiltered and with four filters, at `ef_search` 64 and 256 (one-off, five
timed passes). In nine of the ten cases the pages read were within 2% and the median time
within 7% either way. The tenth, scattered matches at 1% with `ef_search` 256, read 9%
more pages and took 26% longer.

### What a build remembers

Nearly every new link lands in a full neighbour list, which is then pruned: of its
neighbours and the new one, keep those that lead in different directions. Up to 0.5.0 each
prune started from nothing. It worked out every distance in the list and compared the
neighbours with each other again, though most of them had been judged the time before.
That was nine in ten of the distances a build of clustered rows computed. A build now keeps
those distances and verdicts, and looks only at what is new and what that may have changed.

**The index is the same,** byte for byte, so nothing else on this page moves. 0.5.0, the code
after it and pgvector took turns on the same tables:

| | 0.5.0 | now | | pgvector |
|---|---|---|---|---|
| clustered, two helpers | 14.8 s | **8.8 s** | −40% | 10.0 s |
| clustered, one process | 34.9 s | **20.2 s** | −42% | 25.7 s |
| uniform, two helpers | 25.3 s | **18.7 s** | −26% | 23.5 s |
| uniform, one process | 70.5 s | **49.9 s** | −29% | 64.6 s |
| SIFT1M, two helpers | 261 s | **204 s** | −22% | 206 s |
| SIFT1M, one process | 705 s* | 532 s | −25% | **525 s** |

Two helpers on the generated rows are the middle of six builds each, one process the mean of
two. SIFT1M with helpers is the mean of two (0.5.0: one), and one process one build each.
\* Two days earlier, so that row is a rougher comparison than the others. Another project was
running tests on the machine during the six rounds; builds with helpers varied by up to a
third, and the new code was the fastest of the three in all but one of the twelve rounds.

**It costs memory while building:** 802 MB at the peak for SIFT1M where it was 685 MB, so
about 120 bytes a row at the default `m`. pgvector's build on one process peaked at 1172 MB.
It is freed before the index is written.

Rows that arrive sorted by cluster gain least, about 5% in a trial outside Postgres: many new
links reach each list at once there, so few prunes repeat.

### Two ways down instead of one

A search starts in the sparse upper layers of the graph and works its way down. After
0.4.0 it explores the two nearest nodes it meets on each of them, not one, and hands the
sixteen nearest to the next layer. On rows in separate clusters the one nearest node is
sometimes at the edge of the wrong cluster, and a search that follows it finds nothing
right. **Indexes built by earlier versions gain without a `REINDEX`:** nothing in them
changes.

Two indexes built by the released 0.4.0 with helpers off, searched by 0.4.0 and by the
new code, 300 queries each:

| 100 000 rows, `ef_search` 64 | recall@10 | queries that found nothing right |
|---|---|---|
| 100 clusters | 0.977 → **0.987** | 2 → 0 |
| 1000 clusters | 0.986 → **0.999** | 3 → 0 |

**What it costs without a filter.** The two versions of the library took turns over the
same indexes, up to fourteen passes, each query counting at its median. The old one ran
under two names, and the two came out up to 2% apart at this setting:

| Unfiltered, `ef_search` 64 | recall@10 | pages read | p50 |
|---|---|---|---|
| SIFT1M | 0.954 → 0.955 | +1.2% | 1.44 → 1.47 ms (+2%) |
| 100 clusters | 0.993 → 0.996 | −0.6% | 0.69 → 0.70 ms (+1%) |
| 1000 clusters | 0.996 → 0.999 | −2.0% | 0.26 → 0.28 ms (+4%, mean −1%) |

SIFT1M has no separate clusters, so there it pays about 1% for next to nothing.

**With a filter it matters more,** because fewer nodes lead back out of a wrong turn, and
because the sixteen nodes give the search more places to start. It also costs more. Mean
times at `ef_search` 64, and what the old search needed to find as much, trying 64, 80, 96,
128, 160 and 200:

| Filter | before | now | the old search finds that at |
|---|---|---|---|
| 100 clusters, 1% scattered | 0.874 / 4.04 ms | 0.887 / 4.00 ms | 160, 7.14 ms |
| 100 clusters, 10% scattered | 0.981 / 0.78 ms | 0.999 / 0.90 ms | not by 200 |
| 100 clusters, 50% scattered | 0.979 / 0.64 ms | 0.991 / 0.66 ms | not by 200 |
| 100 clusters, 5 of them | 0.871 / 4.46 ms | 0.874 / 4.73 ms | 80, 5.04 ms |
| 100 clusters, 50 of them | 0.896 / 2.07 ms | 0.910 / 2.37 ms | 128, 3.02 ms |
| 1000 clusters, 1% scattered | 0.624 / 5.02 ms | 0.725 / 5.43 ms | 160, 12.5 ms |
| 1000 clusters, 10% scattered | 0.736 / 0.92 ms | 0.899 / 1.00 ms | not by 200 |
| 1000 clusters, 50% scattered | 0.909 / 0.49 ms | 0.966 / 0.48 ms | 200, 1.34 ms |
| SIFT, 200 000 rows, 1% scattered | 0.802 / 3.59 ms | 0.919 / 5.05 ms | 200, 9.31 ms |
| SIFT, 200 000 rows, 10% scattered | 0.910 / 1.30 ms | 0.940 / 1.47 ms | 96, 1.88 ms |
| SIFT, 200 000 rows, 50% scattered | 0.954 / 0.94 ms | 0.952 / 0.98 ms | 64, 0.94 ms |

So at the same setting some filtered searches take longer, 41% at worst, and for the same
answer all but the last are quicker. If a filtered query got slower and its answers were
already good enough, lower `ef_search`.

**What was left.** Exploring four finds nearly every query its cluster, and costs ordinary
searches about 5%. With two, a 10% filter over 1000 small clusters still left 27 of 300
queries with nothing right, against 58 before. [The next
section](#looking-further-under-a-filter) is about those.

Rows inserted into an existing index are placed by the same walk. Of 100 000 clustered rows
inserted one at a time, 19 to 30 have no neighbor in their own cluster, where it was 47 to
61, and recall at `ef_search` 64 averages 0.988, close to the 0.990 of a batch build before
this change (five seeds, outside Postgres). Builds and inserts take about as long as before:
two runs disagreed on which version was faster, by up to 9%.

All of this section is one-off: no script in the repository reproduces it.

### Looking further under a filter

With many small clusters, some filtered searches still ended in the wrong cluster and found
nothing right, and a larger `ef_search` hardly helped. After 0.5.1 a filtered search explores
more of the layer above the bottom one: until it has explored the four nearest nodes that
match, or the sixteen nearest if fewer of them do.
[FILTERING.md](FILTERING.md#c-a-predicate-aware-descent-so-the-search-starts-somewhere-useful)
says why. **Existing indexes gain without a `REINDEX`,** and unfiltered searches do exactly
what they did.

"Before" in this section already has the [nearest rows leading under broad
filters](#broad-filters-led-by-the-nearest-rows), so it shows what this change adds to that.

100 000 rows in 1000 clusters, `ef_search` 64, scattered filters, outside Postgres. 300 or
400 queries on each of five data sets:

| Filter | found nothing right | recall@10 |
|---|---|---|
| 5% | 97 → **2** of 1500 | 0.818 → 0.927 |
| 10% | 196 → **9** of 2000 | 0.879 → 0.987 |
| 20% | 15 → **1** of 1500 | 0.989 → 0.998 |
| 50% | 9 → **1** of 1500 | 0.993 → 0.998 |

A larger `ef_search` hardly helped before: at 256, 145 of the 2000 searches under the 10%
filter still found nothing right.

**What it costs.** The two versions of the library took turns over the same indexes inside
Postgres, five to fifteen passes of 200 queries, each counting at its fastest. The old one
ran under two names, and the two came out at most 1.2% apart. Mean times at `ef_search` 64,
and what the old search needs to find as much:

| Filter | before | now | the old search finds that at |
|---|---|---|---|
| none, 1000 clusters | 0.994 / 0.26 ms | 0.994 / 0.26 ms | 64 |
| none, SIFT, 200 000 rows | 0.982 / 0.87 ms | 0.982 / 0.86 ms | 64 |
| 1000 clusters, 1% scattered | 0.722 / 4.78 ms | 0.744 / 4.79 ms | not by 80, 5.87 ms |
| 1000 clusters, 5% scattered | 0.837 / 1.24 ms | 0.919 / 1.24 ms | not by 200, 3.01 ms |
| 1000 clusters, 10% scattered | 0.913 / 0.88 ms | 0.982 / 0.87 ms | not by 200, 2.10 ms |
| 1000 clusters, 20% scattered | 1.000 / 0.70 ms | 1.000 / 0.71 ms | 64, 0.70 ms |
| 1000 clusters, 50% scattered | 0.994 / 0.48 ms | 0.994 / 0.48 ms | 64, 0.48 ms |
| 1000 clusters, 10 of them | 0.911 / 3.94 ms | 0.913 / 4.03 ms | 72, 4.29 ms |
| 1000 clusters, 100 of them | 0.937 / 1.97 ms | 0.949 / 1.96 ms | 96, 2.52 ms |
| 100 clusters, 1% scattered | 0.886 / 3.55 ms | 0.894 / 3.50 ms | not by 72, 3.69 ms |
| 100 clusters, 10% scattered | 0.994 / 0.81 ms | 0.999 / 0.79 ms | not by 200, 3.83 ms |
| 100 clusters, 50% scattered | 0.996 / 0.77 ms | 0.996 / 0.76 ms | 72, 0.79 ms |
| 100 clusters, 5 of them | 0.879 / 3.82 ms | 0.874 / 3.81 ms | 64, 3.82 ms |
| 100 clusters, 50 of them | 0.881 / 2.23 ms | 0.880 / 2.20 ms | 64, 2.23 ms |
| SIFT, 200 000 rows, 1% scattered | 0.931 / 4.19 ms | 0.941 / 4.30 ms | 80, 4.92 ms |
| SIFT, 200 000 rows, 10% scattered | 0.944 / 1.32 ms | 0.956 / 1.38 ms | 80, 1.58 ms |
| SIFT, 200 000 rows, 50% scattered | 0.982 / 1.04 ms | 0.981 / 1.06 ms | 64, 1.04 ms |

At the same setting no case takes more than 5% longer, and for the same recall most are
quicker. Where recall hardly moves, 200 queries are too few to tell, so those cases were
counted again outside Postgres over 2500 queries on five data sets. **One comes out behind:**
a filter that matches 5 whole clusters of 100 finds slightly less, 0.842 against 0.845, which
the old search would have found about 2% faster. The rest are level or ahead.

**What is left.** Smaller clusters, and more of them, are still harder: over 200 000 rows in
2000 clusters, 11 of 500 searches under a 10% filter found nothing right, against 63 before.

All of this section is one-off: no script in the repository reproduces it.

### Inner product with rows of different lengths

To inner product the longest rows are the nearest ones, whichever row is asking. Up to 0.5.1
the links of an inner product index were chosen by it alone, so every row was linked to the
same few long rows. Nothing led to most of the others, and a search could not always get from
one long row to the next. Now up to three quarters of a row's links are chosen that way and
the rest by L2, under which a row's neighbours are the rows like it. The number of links and
the size of the index stay the same.

"Out of reach" counts the rows that no search can return, however high `ef_search` is. 50 000
rows, 1000 queries, default parameters, before → now:

| | out of reach | recall@10 at 64 | build, CPU time |
|---|---|---|---|
| Last.fm, 64 dimensions | 94.6% → **0.06%** | 0.218 → **0.988** | 4 → 19 s |
| SIFT, log-normal lengths (σ = 0.3) | 83.6% → **0.004%** | 0.9995 → 0.9994 | 12 → 32 s |
| SIFT, lengths from 0.3 to 1 | 27.7% → **0** | 0.9988 → 0.9987 | 18 → 38 s |
| SIFT, lengths that vary by 2% | 0.23% → **0** | 0.9950 → 0.9953 | 18 → 36 s |
| GloVe words, 100 dimensions | 3.4% → **0.14%** | 0.878 → 0.873 | 22 → 51 s |
| SIFT, all of one length (15 000 rows) | 0 → 0 | the same index | the same |

Last.fm holds real vectors for music recommendations, and GloVe real word vectors. The SIFT
rows are real too, but their lengths were made up.

**What it costs.** A row is searched for twice, and its list is pruned without the shortcut
[above](#what-a-build-remembers), if it meets rows of another length. Hence the longer builds.
At `ef_search` 64 a search looks at up to 6% more rows, and on Last.fm at a quarter fewer. At
200 it is up to 16% more. GloVe loses half a point of recall: over five other builds of 10 000
rows it went from 0.962 to 0.956 at 64, and from 0.997 to 0.996 at 200.

**A few odd rows.** One zero vector among 15 000 rows of one length made no difference to the
build time (4.1 and 4.0 s), as few rows meet it. Rows longer than the rest are met by most: one
that was three times as long took the same build from 2.0 to 3.3 s, and one in every thousand
took 8000 rows from 1.3 to 3.5 s. That is not wasted. Before, they put 0.04% and 0.6% of the
rows out of reach, and now none are. Lengths within 0.05% of each other count as equal, which
covers normalized embeddings stored with four decimals.

**Not everything is within reach yet.** Under L2, 0.8% of these GloVe rows are out of reach,
as before: they are far from all others, so they are on nobody's list. The other sets had none
under L2 or cosine, in tables of 15 000 to 30 000 rows. Under cosine, rows that differ only in
length can still be missed if there are about a hundred or more of them.

These are single builds outside Postgres on one thread, made by a program that is not in this
repository.

## Broad filters, led by the nearest rows

Under a filter that keeps a fifth of the rows or more, a search could find less than an
ordinary search with the filter applied afterwards.
[FILTERING.md](FILTERING.md#b-predicate-filtered-expansion-at-search-time) explains why, and
how the 24 nearest rows now lead the search whether they match or not.

The two versions of the library took turns over the same index of 100 000 rows, 100 queries
each, in six to eight passes, each query counting at its median. `ef_search` is 64:

| Filter | filtering afterwards | before | now |
|---|---|---|---|
| 100 clusters, 20% scattered | 0.962 | 0.990 / 0.89 ms | **0.994** / 1.11 ms |
| 100 clusters, 50% scattered | 0.985 | 0.983 / 0.81 ms | **0.990** / 0.92 ms |
| 1000 clusters, 20% scattered | 0.978 | 0.899 / 0.77 ms | **0.989** / 0.92 ms |
| 1000 clusters, 50% scattered | 0.998 | 0.938 / 0.54 ms | **0.998** / 0.61 ms |
| 1000 clusters, the 20% nearest one point | 0.407 | 0.900 / 0.73 ms | **0.977** / 1.17 ms |
| 1000 clusters, the 50% nearest one point | 0.706 | 0.937 / 0.49 ms | **0.989** / 0.67 ms |
| SIFT, 20% scattered | 0.946 | 0.956 / 1.07 ms | **0.981** / 1.41 ms |
| SIFT, 50% scattered | 0.983 | 0.977 / 0.89 ms | **0.988** / 1.21 ms |

Those are medians. The means grew by 10 to 39%, and at `ef_search` 256 by 2 to 12% for the
scattered filters. There the old search still found 0.950 with 1000 clusters and a 20%
filter, and now finds 1.000.

**Other searches do the same work.** Counted in pages, an unfiltered search reads what it did
before, and one with a scattered filter of 1% or 5% at most 0.2% more. Their times still came
out up to 9% apart, in either direction, and 15% in one short run, so the times above can be
off by that much. Fourteen passes brought it within 5%.

**A selective filter that keeps rows close together can still set it off,** because the search
is then among rows that mostly match. For the 5% nearest one point that is 6% more pages with
1000 clusters, where recall goes from 0.884 to 0.922, and about 2% or less on the other two. Rows
without any structure are the worst case: outside Postgres, five sets of 100 000 uniform
vectors with 128 dimensions took 71% more distances for the 5% nearest one point, and recall
went from 0.535 to 0.621.

All of this section is one-off: no script in the repository reproduces it.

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
| 16 | +0.16 ms | +0.31 ms |
| 32 | +0.23 ms | +0.55 ms |
| 64 | +0.35 ms | +1.02 ms |
| 128 | +0.49 ms | +2.06 ms |
| 256 | +0.72 ms | +4.01 ms |

**Read these as a scale from one run, not as calibrated per-point values.**

Two things are robust. **Search is most of a query**: at `ef_search = 256` it is
0.72 of 0.88 ms clustered and 4.01 of 4.20 ms uniform. And **on the uniform
fixture the cost roughly doubles as the budget doubles**, because in 128 uniform
dimensions the walk has no gradient to converge on and spends everything it is
given, and still reaches only 0.672 recall.

It would be tidy to say the clustered walk converges early and leaves its budget
unused, and the recall column forbids it: recall climbs 0.838 → 0.993 between
`ef_search` 16 and 64, so the search is plainly finding more in that range.
Convergence is a fair description only from 128 to 256, where recall has reached
1.000.

**The tail is tight.** The p95 of the same paired deltas is +0.34 to +1.49 ms
clustered, about twice the median at every point.

## What an insert costs

Its own run set, at 32 dimensions:

```bash
# DIMS=32 because that is what the table below reports; the driver's default is
# 128, and the sweep knobs keep it from running the full 100k baseline first.
INSERTS=1 DIMS=32 ROWS=2000 QUERIES=5 scripts/bench_index.sh
```

| rows in index | one row per statement | 100 rows in one statement |
|---|---|---|
| 2 000 | 1.54 ms | 0.60 ms |
| 8 000 | 1.60 ms | 0.61 ms |
| 20 000 | 1.39 ms | 0.62 ms |

Milliseconds per row. The machine wrote more slowly that evening than when the table above
of 0.2.0 was made: the released 0.2.1, 0.3.0 and 0.4.0, run in turn with this version, took
0.57 to 0.61 ms in the last column too. **The cost does not depend on the size of the index**: across
a tenfold growth neither column rises. A single-row statement costs more because it
is a transaction of its own, and waits for its commit to reach disk.

A row still costs about five times what an in-memory build spent on it in 0.5.0 (the same
run's 2 000-row build took 242 ms on one thread, about 0.12 ms a row), and writers to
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
| 16 | 0.30 ms | **0.29 ms** | 0.838 | 0.815 |
| 32 | 0.37 ms | **0.31 ms** | 0.956 | 0.927 |
| 64 | 0.50 ms | **0.39 ms** | 0.993 | 0.972 |
| 128 | 0.65 ms | **0.49 ms** | 1.000 | 0.979 |
| 256 | 0.88 ms | **0.62 ms** | 1.000 | 0.979 |

| | Brindle | pgvector |
|---|---|---|
| build, default settings (two helpers) | **8.8 s** | 10.0 s |
| build, `max_parallel_maintenance_workers = 0` | **20.2 s** | 25.7 s |
| index size | **73 MB** | 79 MB |

**Latency at equal `ef_search`: level at a small beam, behind as it grows.** Brindle
is level at `ef_search = 16` and slower from 32 up: by 28% at 64 and 42% at 256. An
earlier session had 18% and 28%, and another run the same evening 30% and 44%. Of that
the [second way down](#two-ways-down-instead-of-one) is 1 to 2%, measured on its own. The
gap widens with the beam, so it is in the per-node work and not in a fixed cost. The obvious candidates are listed under the asymmetries below.

**How large the gap is depends on how it is measured.** The table times each engine in
a run of its own. With the two taking turns query by query, as the [SIFT1M
comparison](#on-a-public-dataset-sift1m) does, Brindle took 4–7% longer at 16, 8–11%
at 64 and 11–14% at 256, in three repeats on these same rows, with 0.2.0. Whether the
query is planned each time or its plan reused makes no difference to that: planning
costs either engine 0.03 to 0.04 ms.

**Build: 12% faster** with the settings both engines ship with, and 21% on one process
each. It was 21% slower and 1.6× before a build [remembered its
prunes](#what-a-build-remembers), which says how these were measured. pgvector's helpers are Postgres parallel workers, Brindle's are
threads of the one backend, and the same setting limits both.

**Index size: Brindle's is about 8% smaller.**

**Recall: Brindle is ahead at every point here.** So equal `ef_search` is not equal
work for equal answers on this fixture: Brindle at 64 finds more than this pgvector build
does at 256 (0.993 and 0.979) and takes 0.50 ms against 0.62. Do not carry that over to
other data. On [SIFT1M](#on-a-public-dataset-sift1m) the two have the same recall and
pgvector is faster. Read the next section too before quoting either.

### How much recall depends on the build

pgvector's build is randomised, and its recall moves between builds. Brindle's takes a
fixed RNG seed, so it gives the same graph, and the same recall to three decimals, in
every run of this benchmark. The middle column is the graph that 0.3.0 built, linking rows
one at a time, on the same rows. Across all fourteen clustered pgvector builds measured on
this server:

| `ef_search` | Brindle | Brindle 0.3.0 | pgvector (14 builds) |
|---|---|---|---|
| 16 | 0.838 | 0.814 | 0.789 – 0.831 |
| 32 | 0.956 | 0.932 | 0.911 – 0.946 |
| 64 | **0.993** | 0.966 | **0.953 – 0.983** |
| 128 | 1.000 | 0.974 | 0.959 – 0.989 |
| 256 | 1.000 | 0.974 | 0.959 – 0.989 |

**Those are observed minima and maxima over a sample, not bounds**, and any single
figure for pgvector, including the 0.972 in the table above, is one sample rather than
the value.

A fixed seed makes Brindle's figure repeatable, not typical, so other seeds were tried
too: five, outside Postgres, on these rows with 300 queries, before searches had a second
way down. At `ef_search` 64 batches
scored 0.988 to 0.992 and rows linked one at a time 0.961 to 0.971. The gap between them
is not luck, and [its cause](#the-parallel-build) is known.

### The control that makes the fixture point

Both implementations, same uniform fixture, same queries, same ground truth:

| `ef_search` | Brindle | pgvector |
|---|---|---|
| 16 | 0.140 | 0.130 |
| 32 | 0.222 | 0.217 |
| 64 | 0.361 | 0.354 |
| 128 | 0.517 | 0.501 |
| 256 | 0.672 | 0.656 |

A mature implementation scores within about two points of Brindle at every
point on uniform 128-dimensional data. That is the strongest available evidence
that the number measures the dataset and not the index, and it is why the recall
figures in this file should never be quoted without the fixture they came from.
Latency follows the same pattern as the clustered fixture: 1.19 ms against 1.04 ms
at `ef_search = 64`.

On one process both sides also build at least twice as slowly on this fixture (Brindle
49.9 s against 20.2 s; pgvector 64.6 s against 25.7 s): structure makes neighbour
selection converge faster, for both implementations. With the default helpers the two
take 18.7 s and 23.5 s.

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
| 16 | 0.827 | 0.831 | 1,501 | **1,725** | 0.66 ms | **0.58 ms** |
| 32 | 0.914 | 0.918 | 966 | **1,090** | 1.03 ms | **0.92 ms** |
| 64 | 0.966 | 0.967 | 612 | **683** | 1.67 ms | **1.51 ms** |
| 128 | 0.989 | 0.989 | 349 | **387** | 2.97 ms | **2.67 ms** |
| 256 | 0.997 | 0.997 | 198 | **219** | 5.22 ms | **4.74 ms** |
| 512 | 0.999 | 0.999 | 112 | **121** | 9.30 ms | **8.55 ms** |

| | Brindle | pgvector |
|---|---|---|
| build, default settings (two helpers) | 204 s | 206 s |
| build, one process | 532 s | 525 s |
| index size | **726 MB** | 782 MB |

**The same recall, a little over 10% slower.** At equal `ef_search` the two are within half
a point of recall of each other everywhere, and Brindle's median latency is 9–15% higher
at the eleven points measured, most at the smallest. It was 9–11% the time before, when a
search still had [one way down](#two-ways-down-instead-of-one). Builds take
as long as each other. This is
the job pgvector is built for, and Brindle's design does nothing extra for it. How much
of the gap comes from that design is not known: pgvector is also compiled for this
processor and Brindle is not ([the
asymmetries](#ways-this-comparison-is-still-not-apples-to-apples) apply here too).

How it was measured:

- **Build times** were measured two days after the searches, with [the code after
  0.5.0](#what-a-build-remembers), which builds the same index. With helpers they are the mean
  of two builds of each engine, taking turns: 213 and 194 s, 211 and 201 s. On one process
  each was built once.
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
| 50% | 64 | **0.937** / 1.05 ms | 0.817 / **0.56** | 0.657 / 0.79 | 1.000 / 26.8 |
| 50% | 256 | **0.960** / 1.78 | 0.827 / **0.83** | 0.723 / 1.03 | " |
| 10% | 64 | **0.800** / 3.75 | 0.650 / 4.71 | 0.170 / **0.78** | 1.000 / 16.3 |
| 10% | 256 | **0.880** / 9.28 | 0.677 / 4.63 | 0.200 / **1.32** | " |
| 5% | 64 | **0.710** / 4.10 | 0.663 / 5.47 | 0.113 / **0.81** | 1.000 / 14.9 |
| 5% | 256 | **0.817** / 10.4 | 0.687 / 5.45 | 0.143 / **1.33** | " |
| 1% | 64 | **0.980** / 5.90 | 0.080 / 47.5 | 0.030 / **0.81** | 1.000 / 13.6 |
| 1% | 256 | **1.000** / 16.3 | 0.083 / 46.4 | 0.033 / **1.34** | " |

`exact` is a sequential scan with the index disabled; it has no `ef_search`, so
one figure covers both rows.

**Recall is what nobody else reaches, and at the default beam it is the faster
index too.** At 1% selectivity Brindle answers at 0.980<!--local,1,64,brindle,recall--> recall in 5.90<!--local,1,64,brindle,ms--> ms.
pgvector's iterative scan reaches 0.080<!--local,1,64,pgv_iter,recall--> in 47.5<!--local,1,64,pgv_iter,ms--> ms: Brindle finds twelve
times as many of the true rows in about an eighth of the time. The exact scan,
always correct, takes 13.6<!--local,1,-,exact,ms--> ms, more than twice Brindle's latency for the last two
points of recall. At 10% and 5% the picture is the same: Brindle is ahead of
iterative scan on recall and on latency, and faster than the exact scan.

**At 50% iterative scan is faster.** Brindle answers at 0.937<!--local,50,64,brindle,recall--> in
1.05<!--local,50,64,brindle,ms--> ms against iterative scan's 0.817<!--local,50,64,pgv_iter,recall--> in 0.56<!--local,50,64,pgv_iter,ms--> ms; both are far below the exact
scan's 26.8<!--local,50,-,exact,ms--> ms. Half the rows match, so a typical query starts inside or
beside the matching region and seldom needs to bridge.

**Post-filtering is the fastest column at every tight point and the least
useful.** 0.030<!--local,1,64,pgv_post,recall--> recall means it found, on average, less than a third of one of the
ten rows the query asked for. Speed on a wrong answer is not a trade-off.

**The wide beam is where Brindle still costs more.** At `ef_search` 256 it
takes 9.28<!--local,10,256,brindle,ms--> to 16.3<!--local,1,256,brindle,ms--> ms at the tight end: slower than iterative scan at 10%
and 5%, and at 1% slower than the exact scan, though still well ahead of
iterative scan's 46.4<!--local,1,256,pgv_iter,ms--> ms there.

### pgvector's figure is a range, not a number

pgvector's build is randomised and Brindle's is not — a point this document makes
at length above, and which an earlier draft of *this* section then ignored by
quoting one run as though it were the value.

The harness measures three builds of pgvector's index at the headline point and
reports each. Iterative-scan recall at 1% correlated ranged **0.057 – 0.120** over 36
builds in earlier sessions, and the six made for this version, in two runs, stayed within that.
Brindle's figure at that point is identical in every run. In the run above the three
took about 48 ms.

### What pgvector's scan budget actually buys

pgvector's iterative scan is bounded by two settings, and **they bind in
sequence** — which is why two earlier drafts of this section got it wrong from
opposite directions. Measured at 1% correlated, `ef_search` 64, by the harness
itself (`=== what the pgvector scan budget buys ===`):

| mode | `max_scan_tuples` | `scan_mem_multiplier` | recall | p50 |
|---|---|---|---|---|
| relaxed_order | 20 000 (default) | 1 (default) | 0.080 | 47.8 ms |
| relaxed_order | 20 000 | 8 | 0.080 | 48.0 ms |
| relaxed_order | 1 000 000 | 1 | 0.153 | 93.3 ms |
| relaxed_order | 1 000 000 | 8 | **0.837** | 139.3 ms |
| strict_order | 1 000 000 | 8 | 0.053 | 141.4 ms |

**Raising `scan_mem_multiplier` alone changes nothing**: the first two rows of
that table have the same recall, because `max_scan_tuples` binds first. Raising
tuples alone helps a little; only both together get pgvector near its ceiling.

So pgvector's best case at 1% correlated is the fourth row above, against
Brindle's 0.980<!--local,1,64,brindle,recall--> at 5.90<!--local,1,64,brindle,ms--> ms: still behind on recall, and about 24 times
slower. That row depends most on the build pgvector drew: in the other run made for this
version it found 77%, and in the two before those 63% and 85%. `relaxed_order` is the better
mode; `strict_order` at the same open budget is the last row.

### Uncorrelated predicate — where Brindle does *not* win

| selectivity | ef | brindle | pgv_iter | pgv_post | exact |
|---|---|---|---|---|---|
| 50% | 64 | **0.993** / 1.05 ms | 0.947 / **0.54** | 0.947 / 0.78 | 1.000 / 24.5 |
| 50% | 256 | **1.000** / 1.64 | 0.957 / **0.82** | 0.957 / 0.98 | " |
| 10% | 64 | **1.000** / 1.09 | 0.960 / 0.85 | 0.543 / **0.83** | 1.000 / 15.4 |
| 10% | 256 | **1.000** / 2.83 | 0.967 / **0.86** | 0.967 / 1.10 | " |
| 5% | 64 | **0.997** / 1.54 | 0.967 / 1.05 | 0.233 / **0.82** | 1.000 / 14.3 |
| 5% | 256 | **0.997** / 4.22 | 0.967 / **0.97** | 0.927 / 1.23 | " |
| 1% | 64 | 0.920 / 3.70 | **0.943** / 2.68 | 0.030 / **0.81** | 1.000 / 13.3 |
| 1% | 256 | **0.987** / 14.4 | 0.957 / 2.76 | 0.217 / **1.36** | " |

When matching rows are spread through every neighbourhood, iterative scan is
excellent. **It is faster than Brindle in every cell.** At the default beam Brindle
takes 38% longer at 1% (3.70<!--spread,1,64,brindle,ms--> ms against 2.68<!--spread,1,64,pgv_iter,ms-->) and 92% longer at 50%, where it also
follows [rows that do not match](#broad-filters-led-by-the-nearest-rows). At the wide one it
takes three to five times as long from 10% down, and at 1% longer than the exact scan.
That last cell is where the [second way down](#two-ways-down-instead-of-one) shows most:
it finds two points more than it did without, and takes a third longer.

**The recall columns depend on which build pgvector drew,** and the one in this table missed
more than most. Brindle is ahead here in every cell but 1% at the default beam. In the two
runs before, on the same rows and queries, pgvector found every row at 5% and Brindle was a
third of a point behind; at 10% and 50% they were level or nearly so.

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
| 10% | 0.800 | 0.880 | 0.993 | 0.997 |
| 5% | 0.710 | 0.817 | 0.860 | 0.970 |
| 1% | 0.980 | 1.000 | 1.000 | 1.000 |

A *moderately* selective correlated filter is the hardest shape: the matching
set is large enough (5 000–10 000 rows) that the beam fills with rows that match
but are not near, and the search stops with its budget nominally spent. At 1%
the matching region is small and tight enough to cover; at 50% most of a query's
true neighbours already match. All three are within three points of the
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
- **Thirty queries are few, and a change to Brindle can move a cell by chance.** When filtered
  searches began to [look further](#looking-further-under-a-filter), the correlated 10% cells
  lost 2 of their 300 true rows at the default beam and 8 at the wide one. Over 2000 queries on
  five data sets like this one, the two versions came out within a quarter of a point of each
  other, which is no more than chance. That check is one-off: no script in the repository
  reproduces it.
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
- **Cheaper inserts.** A build remembers what it found out about each neighbour list. An
  insert into an existing index still judges every list it changes from the start.
- **Smaller inline attributes.** Every value takes nine bytes beside every edge,
  and most are small integers. Packing them would shrink an index with attribute
  columns, and with it the cost to unfiltered queries.
- **`maintenance_work_mem` is ignored by the build.** Not a tuning knob, a
  missing behaviour: the build allocates its graph without bound in backend
  memory.
- **A cold-cache number** — after a restart with the OS cache dropped — is now
  meaningful for both sides, since both read the same kind of pages.
