# Brindle — Filter-Aware Search (the differentiator)

This is the heart of the project: making vector search stay accurate when a SQL
predicate also has to hold. It's also the best thing to be able to explain in an
interview, so this doc keeps the *intuition* front and center.

---

## 1. Why naive filtering fails

Given `ORDER BY embedding <=> q WHERE p(row)` you have three naive options:

1. **Post-filter.** Run normal ANN for the top-`ef_search`, then drop rows where
   `p` is false. If `p` is selective (say 5% of rows match), almost everything the
   graph found gets discarded — the index spent its whole budget visiting nodes
   that don't qualify. Recall collapses.
2. **Pre-filter + brute force.** Compute the bitmap of rows where `p` holds, then
   scan them exactly. Great when the bitmap is small; O(n·d) and unusable when the
   predicate matches millions of rows.
3. **Pre-filter + per-predicate index.** Build a separate ANN index per filter
   value. Only works for a tiny, known set of predicates; combinatorial otherwise.

pgvector's **iterative scan** (v0.8) is a smarter version of (1): it keeps pulling
more candidates from the graph until enough pass the filter. It helps, but recall
and latency still degrade as selectivity rises because traversal is **blind to the
predicate** — it can't preferentially walk toward matching regions.

## 2. The idea: predicate-aware traversal (ACORN-style)

Brindle's approach follows [ACORN (Patel et al., 2024)](https://arxiv.org/abs/2403.04871):
keep the graph navigable *even after non-matching nodes are removed*, so the
search can hop across filtered-out nodes instead of dead-ending on them.

Two ingredients:

### (a) γ-dense edges at build time

A normal HNSW node keeps `M` neighbors. If a predicate filters out, say, 90% of
nodes, a node may have **zero** surviving neighbors → the matching subgraph
fragments → traversal gets stuck. ACORN's fix: build with **`M · γ`** candidate
neighbors per node (a denser graph), so that for predicates down to selectivity
~`1/γ`, each node still has enough *matching* neighbors to stay connected.

`γ` (gamma) is the predicate-robustness knob: higher `γ` → more resilient to
selective filters → more memory and build time. Brindle exposes it as a build
option and GUC.

### (b) predicate-filtered expansion at search time

During greedy search, when expanding a node's neighbor list, Brindle evaluates the
predicate on each neighbor and **only admits matching neighbors** to the result
set — but it still *uses* non-matching neighbors as stepping stones (ACORN's
"predicate subgraph traversal") to preserve reachability. Net effect: the
`ef_search` budget is spent entirely on nodes that can actually be answers.

```
for each candidate c popped from the frontier:
    matching = 0
    for n in neighbors(c):                   # neighbors() may be γ-dense
        if predicate.matches(n):             # cheap check against stored attrs
            consider(n); matching += 1       # frontier, and results if live

    if matching < m:                         # too thin to stay navigable
        for n in the non-matching neighbors: # at most m of them
            for nn in neighbors(n):          # ACORN: hop over n, never past nn
                if predicate.matches(nn):
                    consider(nn); matching += 1
                if matching >= m: break

    if matching == 0 and detours_left:       # no match within two hops at all
        for n in neighbors(c):
            consider(n)                      # routes only; never returned

    if broad and c is among the 24 nearest met:   # layer 0 only, see below
        for n in the first m non-matching neighbors:
            score(n)                         # leads the walk if it is as near
```

**Why it terminates and stays cheap.** One expansion reaches at most two hops — a
node arrived at across a bridge is not itself bridged over *within that
expansion*, though it expands normally once it is popped — so each expansion is
bounded work. What terminates the search is the visited set: a node joins the
frontier only on first sight, so there are at most *n* expansions. The two-hop
scan also stops as soon as it has produced `m` matching neighbors, so an
unselective predicate hardly bridges at all. What bridging mostly spends is
*predicate evaluations* rather than distance computations: a two-hop node is
scored only if it matches, and Tier-1 attributes are tested inline without
touching a vector.

The last clause is the escape hatch for the case γ was supposed to prevent: under
a very selective predicate a node can have no match anywhere in its two-hop
neighborhood. Walking on through non-matching nodes (which still can never be
returned) beats returning nothing. Unlike the two-hop scan, this branch *does*
score non-matching nodes — that is how it walks through them — so the allowance
is charged per node **enqueued**, not per stranded node. Charging per stranded
node would let one unit of allowance queue an entire neighbor list, each member of
which then pays a two-hop scan of its own when popped: work quadratic in the
degree, and so worst on exactly the γ-dense graphs the feature is built around.
With the per-node charge, an unsatisfiable predicate over a 20 000-node graph
costs ~560 expansions and ~740 vector distances per query, and that bill is flat
in the size of the graph: over 60 000 nodes it is ~560 and ~780.

**Under a broad predicate the nearest rows lead, matching or not.** With half the
rows matching, an expansion has its `m` matches at once and never bridges, so the
walk sees only what matching rows link to. A row that only non-matching rows link to
is then out of reach, and so is a small cluster entered through one, however large
`ef_search` is. Filtering *after* an ordinary search does not have that problem, and
used to find more: on 100 000 rows in 1 000 clusters with a 20% filter at `ef_search`
64, 0.962 against 0.882.

So on layer 0 a filtered walk also keeps the 24 nearest rows it has met, of either
kind, and expands those in order of distance along with the frontier. Expanding one
scores its first `m` non-matching neighbours too, which is how the next nearest are
met. Non-matching rows still never enter the results. The same search now finds 0.992.

It costs distances, 20 to 90% more of them at `ef_search` 64 and 10 to 40% more time,
and buys nothing when few rows match: there the walk already bridges at every step. So
it applies only while at least one in seven of the rows listed so far matches. At 5%
and below, a predicate that is spread evenly does the same work as before. One that
follows position can still switch it on, because a search inside the matching region
sees mostly matches.

### (c) a predicate-aware descent, so the search starts somewhere useful

(a) and (b) both work *locally*: they keep the matching subgraph connected around
wherever the search already is. Neither answers the prior question of **where to
start**, and that is a separate failure with a much sharper edge.

The layer descent picks an entry point near the *query*. When the predicate
correlates with position — a tenant whose documents cluster, a price band, a
date range — the matching rows are not near the query at all, and layer 0 cannot
get to them: one hop there covers one node's spacing, so crossing a region of
*n* non-matching nodes costs an allowance proportional to *n*. Measured on a
10 000-node grid whose filter selects columns 46 apart, this returned **zero
rows** — not degraded recall, none — at every `ef_search` below 5000, while an
uncorrelated filter of the same 5% selectivity was answered essentially
perfectly. Raising γ does not help: γ = 1, 4 and 16 all returned nothing.
Densifying edges reconnects a *thinned* neighborhood; it does not move the
search somewhere else.

The upper layers are the answer, because they are built for exactly this — each
one is sparser, so a hop there covers far more ground. So the descent does two
things per layer instead of one:

```
nav = descend(query, nav, layer=lc)                 # the nearest nodes, matching or not
if one of nav matches:
    seed = the nearer of seed and the nearest of nav that matches
else:
    seed = search_layer(query, [nav[0], seed], ef=1, layer=lc, pred)   # nearest match here
```

Navigation goes through every node, matching or not, because the nearest nodes to
the query do not depend on the filter. The second step is the filter's own: it hands
one foothold in the matching set down to the next layer. Under a broad filter
navigation has nearly always met one. Under a selective or a correlated one it often
has not, and a predicate-aware probe looks for it, seeded from the nearest node
navigation just found *and* from what the layer above found. Layer 0 is then entered
from both: the usual entry points, and a node that actually matches. It starts
inside the matching region instead of tens of hops from it. No more than `ef_search`
of the usual ones are used, because each is explored out of the allowance
[below](#what-bounds-all-this) whether it matches or not.

Navigation explores the two nearest nodes it meets on a layer, where plain HNSW
explores one, and hands the sixteen nearest down. Deleted nodes lead on but do not count.
That is not about filters: on rows in separate clusters the nearest node is sometimes at
the edge of the wrong cluster, and what is below seldom leads out of it.
[BENCHMARKS.md](BENCHMARKS.md#two-ways-down-instead-of-one) has the measurements.

**On layer 1 a filter makes navigation look further.** With many small clusters, about one
way down in seven still ends outside the query's own cluster. Without a filter that hardly
matters: every node on layer 0 leads on, and nearly every search finds its way over. Under a
selective one only matching nodes do, and a search that starts in the wrong cluster stays
there. In every lost search we traced, no row of the right cluster was ever looked at. So on
the last layer above the bottom, a filtered search goes on until it has explored:

- the **four nearest nodes that match**, or
- the **sixteen nearest** of any kind, if fewer than four of those match.

Deleted nodes count as neither, but it stops after sixteen of them, so that a table with
many deleted rows does not make every search long.

The rarer the matches, the further it looks. A filter that nearly every row passes costs a
search two more nodes there; one that a tenth of the rows pass usually costs it all
sixteen. That is the cheap place for it: a list on layer 1 is half as long as one on layer
0, and looking further on layer 0 instead cost more and found less.
[BENCHMARKS.md](BENCHMARKS.md#looking-further-under-a-filter) has the measurements.

One foothold per layer is enough; carrying 2, 4 or 8 down measured no better,
because what the probe has to get right is *which region*, and the layer below
re-probes from wherever it lands.

### (d) a last resort when the matching subgraph fragments

(a) through (c) all assume that once the search is *in* the right region it can
move around inside it. A selective predicate can break that assumption without
moving the matching rows anywhere: at one node in twenty matching and ~2m
neighbours each, a matching node typically has one or two matching neighbours
and they are frequently each other's. The matching subgraph stops being one
graph and becomes a scatter of small components.

The traversal above bridges only when an expansion finds **no** match within two
hops. A node with even one matching neighbour therefore never bridges out, and
the walk stays inside whichever component it entered. Worse than the recall loss
is what it does to the knob: once that component is exhausted the frontier is
empty, so **`ef_search` stops buying anything at all**. Measured on a 10 000-node
grid with a hash-derived 1%-selective label, recall@10 went 0.356 → 0.455 →
0.526 → 0.530 for `ef_search` 64 → 128 → 256 → 512, and at 2% it was flat from
128 onward. A wider beam cannot help a search that has nothing left to expand.

The fix is to remember the expansions that did *not* bridge, and to go back to
them — nearest first — when the walk ends with the result heap unfilled:

```
walk the frontier as usual
while the heap is unfilled and detours remain:
    for each expansion that found a match and so never bridged:
        bridge out of it
    resume the walk
```

**Deliberately a last resort.** Loosening the rule up in the expansion instead —
bridge whenever the heap is unfilled — also fixes the fragmentation, and pays on
every selective query rather than only the stranded ones: measured on 20 000 rows
at 128 dimensions, 3.8–4.4× the latency at 1% selectivity. The last-resort form
costs nothing wherever the heap fills — at `ef_search` 64 its distance,
expansion and detour counters and its recall are *identical* to not having it —
and turns the ceiling back into a curve: 0.915 → **0.998** at `ef_search` 256,
0.928 → **1.000** at 1024.

**And it is not free where it does fire.** Whenever the matching set is smaller
than `ef_search` the result heap can never fill, so the rescue runs on every such
query and spends the layer-0 detour allowance in full. Measured on the same
index at 1% selectivity — about 200 matching rows — `ef_search` 256 goes from 245
to 1302 distances per query (0.79 → 5.73 ms) for recall 0.933 → 0.997, and
`ef_search` 1024 from 245 to 4376 (0.77 → 20.87 ms) for 0.933 → 1.000. That is
the trade on offer: recall that was previously unreachable at any setting, bought
with work proportional to the allowance. It stays inside the bounds below, and
the stopping rule is worth knowing — the rescue runs until the heap holds
`ef_search` matches, not until it holds the `k` the query asked for.

### What bounds all this

A filtered search may walk through nodes it can never return, so the result heap
cannot be what stops it — under a selective predicate that heap is exactly what
stays empty. Two allowances do. Neither is *per layer*, since a per-layer
allowance would multiply by a layer count that grows with the graph; both are
sized from `ef_search`, but as separate multiples of it, because the width of the
result beam and the distance a search must cover to *find* results answer
different questions — tying them together is what made a matching region a few
dozen hops away unreachable at any sane `ef_search`.

| Allowance | Default | Scope | What it bounds |
|---|---|---|---|
| detours | `4 × ef_search` non-matching nodes enqueued | one for the descent probe, one for layer 0 | both walks through non-matching ground: the two-hop-stranded case above, and the rescue in § 2(d), which is the larger consumer of layer 0's share |
| expansions | `16 × ef_search` nodes popped and expanded | every predicate-aware layer search, together | the filtered walk, whatever the predicate does |

The non-matching rows that lead under a broad predicate (§ 2(b)) draw on the second one,
and on the first only where they are stranded, like any other row. Expanding one scores at
most `m` more rows than it otherwise would.

The detour allowance is *per phase* rather than per search, because the descent
probe and the layer-0 walk spend it on different jobs — finding a region that
matches, then searching inside it — and the probe's job is the one with no
natural limit, since a probe that finds nothing keeps looking. Sharing one pot
lets the probe arrive at layer 0 with nothing left, which is exactly the query
that most needs a fallback there: measured on a 100 000-node graph with 18
matching rows, one pot returned no rows at all where two return some. It is the
split that matters, not the total; both halves stay fixed multiples of
`ef_search`, so the bill is still flat in the size of the graph.

The second exists because the first cannot bound everything. A node that
*matches* but is tombstoned never triggers a detour — it satisfies the predicate
— yet it can never fill the result heap either, and a filtered search
deliberately keeps going while that heap is under-filled. With every match
deleted, nothing about the predicate ends the walk: measured, the search expanded
206 nodes at n = 2000 and 2007 at n = 20 000, i.e. Θ(*n*). The expansion
allowance holds it to 538 and 1052 — the second being the ceiling itself plus what
navigation spends on its way down.

**What it does not bound, and the honest limit of the claim.** Only the
predicate-aware layer searches draw on it. The descent's *navigation* half goes
by distance alone, matching or not, and stops by itself once it has explored the
nearest few live nodes it met. An unfiltered layer search has the same missing
stop condition: nothing is admissible, so the farthest-result cutoff is never
armed and it sweeps the layer. That is invisible while any live row exists,
because navigation admits every live node whatever the predicate says. It shows
up when *every* row is tombstoned, not merely every matching one: measured on
the same fixture, a filtered search then expands 622 nodes at n = 2000 and 2353
at n = 20 000, of which the allowance accounts for 1024 and the unbounded
navigation for the rest.

So the ceiling above bounds the filtered walk, not the whole query. A plain
unfiltered search has the same hole and always did — with every row tombstoned it
expands 2143 nodes at n = 2000 and 21 329 at n = 20 000. Closing it means
changing where an unfiltered search stops, which is a decision about plain HNSW
recall rather than about filtering, so it is left alone here: the allowances are
drawn on by the filtered path only, and an unfiltered search is unchanged in
results and in cost.

The detour default is 4× rather than 1× because it is measurably free where it
is not needed. On the correlated fixture it lifts recall@10 from 0.93 to 1.00 at
5% selectivity and from 0.67 to 0.90 at 1%; on an *uncorrelated* filter recall
and cost are identical at 1× and 4×, to the distance, because a detour is only
ever charged where two hops turn up no match at all, which there is almost
nowhere. What it does cost is ~3× on a predicate nothing satisfies — 175
expansions per query at 1×, 559 at 4× — a bill that stays flat in the size of
the graph.

## 3. How predicates reach the index

The honest hard part in Postgres is *getting the predicate to the traversal cheaply*.
Brindle ships this in increasing order of difficulty:

### Tier 1 — indexed attributes (first target)

At `CREATE INDEX` time, the user declares which columns participate in filtering
as **key columns after the vector**; Brindle stores those attribute values
**inside the index** next to each vector:

```sql
CREATE INDEX ON docs USING brindle (embedding, tenant_id, status, created_at);
```

**Not `INCLUDE (...)`, and the distinction is the whole mechanism.** Postgres
matches a `WHERE` clause to an index column only if that column is part of the
*search key*. An `INCLUDE` column is payload: it can satisfy an index-only scan,
but a qual on it never reaches the access method — the planner leaves it as an
executor `Filter`, so the scan returns its `ef_search` candidates and the filter
is applied afterwards. That is post-filtering, which is the thing this design
exists to avoid. When the predicate is selective enough to matter it would
under-fill `LIMIT k`, so the planner reads the whole table instead.

An earlier draft of this document specified `INCLUDE`. It was wrong: measured,
the access method received `nkeys = 0` and the plan read `Filter:` rather than
`Index Cond:`.

Filterable columns must have a brindle operator class. Anything without one is
refused at `CREATE INDEX` with Postgres's own "no default operator class" error
rather than being silently unfilterable. What each type is stored as decides what
it can be asked:

| Type | Stored as | Comparisons |
|---|---|---|
| `bool`, `int2`, `int4`, `int8` | the value | `=` `<` `<=` `>=` `>` |
| `float4`, `float8` | the value | `=` `<` `<=` `>=` `>` |
| `date` | days since 2000-01-01 | `=` `<` `<=` `>=` `>` |
| `timestamp`, `timestamptz` | microseconds since 2000-01-01 | `=` `<` `<=` `>=` `>` |
| enums | the label's OID | `=` |
| `text`, `uuid`; `varchar` and domains over text | a 64-bit hash | `=` |

Supported predicate shapes in Tier 1, as shipped:
- **equality**: `tenant_id = 42`, `status = 'active'`.
- **lists**: `tenant_id IN (1, 2, 3)`, `status = ANY ($1)`, on every type above.
- **range**: `price < 50`, `created_at >= '2026-01-01'` — `<`, `<=`, `>=`, `>`.
- **conjunctions** of the above (`AND`).

These are evaluated with zero heap access during traversal — the whole point.

**Text is compared by hash, then for real.** Two different strings can share a
hash, so for a filter on `text` or `uuid` the executor compares the actual values
of each row before returning it. A collision therefore costs one of the
`ef_search` places and never a wrong row. The hash is SipHash-2-4, for which
finding a string that collides with a chosen one is not practical; that matters
when tenants name their own labels.

**A nondeterministic collation is refused** at `CREATE INDEX`, for example a
case-insensitive one. There `=` holds between strings with different bytes, which
hash differently, and the index would miss them. Leave the column out, or index it
as `(status COLLATE "C")` and filter with the same collation.

**Both sides must be the same kind of value.** Integer widths mix, so
`bigint_col = 42` pushes without a cast, and so do the two float widths. Other
pairs are applied after the search:
- an integer against a float;
- a `date`, `timestamp` or `timestamptz` against another of the three, because the
  answer depends on the session's time zone or the two are stored in different
  units. A plain literal takes the column's type and is fine; write
  `created_at >= current_date::timestamptz` rather than
  `created_at >= current_date`.

Also applied after the search: `OR`, `NOT` (`NOT IN` and `<>` with it), `LIKE`, and
ranges on text or enums.

**A list is one test, not one search per value.** Each row is looked up in the sorted
list during the single walk, so the results still arrive in distance order, and a
thousand values add well under a millisecond to the search. (Postgres itself takes
longer to plan a query with that many written out.) A NULL in the list matches
nothing, and an empty list finds nothing. `price < ANY (...)` works too, as a
comparison with the largest value.

Postgres 16 needs help with this. Its planner assumes a list on any column but the
first puts an index scan out of order, and drops the list from every scan chosen for
its order. Brindle puts it back while the scan is being priced
(`src/index_am/list_clauses.rs`); Postgres 17 no longer makes that assumption.

`char(n)` and `citext` columns are refused, because their `=` is not text's: the first
ignores trailing spaces and the second ignores case. Index the expression instead,
`(code::text)`, and filter on that same expression.

Anything the index cannot express is left to the executor rather than dropped,
and the scan reports a recheck for it — so a refused qual costs recall, never
correctness.

Float comparisons follow PostgreSQL's total order, not IEEE 754's: `'NaN' =
'NaN'` is true and `NaN` sorts above every other value. That matters because a
recheck can only *remove* rows the index returned, never recover ones it never
returned — so an index that drops rows cannot be made correct at the boundary,
and the ordering itself has to match SQL's.

### Tier 2 — bitmap handoff

For predicates Brindle doesn't store inline, accept a precomputed **`roaring`-style
bitmap** of qualifying row TIDs (produced by other Postgres indexes via a bitmap
scan) and intersect during traversal. Bridges arbitrary predicates at the cost of
building the bitmap first.

### Tier 3 — arbitrary expression pushdown (research frontier)

Calling back into the executor to evaluate an arbitrary `WHERE` expression per
visited node is the fully general version. It's expensive and fiddly (expression
context, memory contexts, visibility) — documented as a frontier, not promised.
Being explicit about this boundary is part of the project's credibility.

## 4. Parameters

| Knob | Where | Meaning | Trade-off |
|---|---|---|---|
| `m` | build | base neighbors/node | recall vs size |
| `ef_construction` | build | candidate pool at build | build quality vs time |
| `gamma` (γ) | build | edge density multiplier for filter-robustness | filter recall vs memory/build |
| `brindle.ef_search` | query GUC | candidate pool at search | recall vs latency |

`ef_search` is the only query-time knob: the filtered path's two allowances are
fixed multiples of it (§2, "What bounds all this") rather than settings of their
own, so raising it widens the beam and the reach together.

## 5. How we'll prove it works

The claim "Brindle keeps recall under filters" is meaningless without numbers, so
`benches/sql/selectivity.sql` sweeps **predicate selectivity** (50% → 1%, the
range `ntile(100)` can express exactly) and reports **recall@10** and **QPS**
for:

- Brindle (γ-dense + predicate-aware),
- pgvector post-filter,
- pgvector iterative scan,
- brute-force exact (the recall ceiling).

The deliverable is a chart in the README showing where predicate-aware traversal
wins. If it *doesn't* win in some regime, we say so — that honesty is worth more
than a marketing number. It does not win everywhere: see
[BENCHMARKS.md](BENCHMARKS.md) § "Filtered search across selectivity", which
reports the uncorrelated case where pgvector's iterative scan is ahead.

## References

- Patel et al., *ACORN: Performant and Predicate-Agnostic Search Over Vector
  Embeddings and Structured Data* (2024) — https://arxiv.org/abs/2403.04871
- Malkov & Yashunin, *Efficient and robust approximate nearest neighbor search
  using HNSW graphs* (2016) — https://arxiv.org/abs/1603.09320
- pgvector iterative scan — https://github.com/pgvector/pgvector
