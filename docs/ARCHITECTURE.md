# Brindle — Architecture

This document explains *what* Brindle is, *why* it exists given the crowded
Postgres-vector landscape, and *how* it's structured internally.

---

## 1. Problem statement

Retrieval for AI applications (RAG, semantic search, recommendations) almost
never asks "find the nearest vectors" in isolation. It asks "find the nearest
vectors **that also satisfy these constraints**":

- multi-tenant isolation (`tenant_id = ?`)
- access control (`acl @> ?`)
- recency / range (`created_at > now() - interval '30 days'`, `price < ?`)
- categorical filters (`status = 'active'`, `lang = 'en'`)

It also frequently wants **hybrid** ranking: combine semantic similarity with
exact keyword/lexical matching (BM25-style), because embeddings miss rare tokens,
IDs, and exact phrases.

These two needs — **filtered ANN** and **hybrid ranking** — are exactly where the
current Postgres ecosystem is weakest. Brindle is built around them.

## 2. Competitive landscape (why Brindle is differentiated)

| Project | Lang | Core strength | Filtering story |
|---|---|---|---|
| **pgvector** | C | The default. HNSW + IVFFlat, native WAL-safe storage | Post-filter; v0.8 *iterative scan* mitigates but trades recall/latency |
| **pgvectorscale** | Rust/pgrx | StreamingDiskANN, Statistical Binary Quantization, disk-friendly | Label-set filtering only (not arbitrary predicates) |
| **VectorChord** (ex-`pgvecto.rs`) | Rust/pgrx | RaBitQ quantization, hierarchical k-means, very high QPS@recall | Speed/quant focused |
| **ParadeDB `pg_search`** | Rust/pgrx | True BM25 via Tantivy, hybrid via RRF | Lexical-first; vector is secondary |

**Takeaway:** the heavyweights compete on speed, memory, and scale. The
*arbitrary-predicate filtered search* problem and *unified hybrid ranking* remain
genuinely under-served in open source. That gap is Brindle's reason to exist — and
it's a tractable, well-bounded target for a focused project rather than a
race against funded teams on quantization.

### The filtered-search problem, concretely

With HNSW and the default `ef_search = 40`, a filter that matches 10% of rows
leaves ~4 usable results on average — the graph search spends its budget visiting
nodes the predicate then discards. Increasing `ef_search` recovers recall but
costs latency super-linearly. Pre-filtering into a bitmap and brute-forcing is
fine for tiny result sets and catastrophic for large ones. The principled fix is
**predicate-aware traversal**, the subject of [FILTERING.md](FILTERING.md).

## 3. System overview

```
                     SQL surface
   CREATE INDEX ... USING brindle (embedding vector_cosine_ops)
   SELECT ... ORDER BY embedding <=> $1 WHERE meta_filter
   SELECT brindle_hybrid(query_text => ?, query_vec => ?, k => 10)
        │
        ▼
┌─────────────────────────────────────────────────────────────┐
│  pgrx binding layer                                          │
│   • #[pg_extern] functions (distance, hybrid, utilities)    │
│   • Index Access Method (IndexAmRoutine)  ── Phase 1+        │
│       ambuild · aminsert · ambeginscan · amgettuple ·       │
│       amrescan · amendscan · ambulkdelete · amvacuumcleanup │
└─────────────────────────────────────────────────────────────┘
        │                  │                    │
        ▼                  ▼                    ▼
┌──────────────┐  ┌──────────────────┐  ┌──────────────────────┐
│ Graph engine │  │  Filter layer    │  │  Storage layer       │
│ HNSW + ACORN │  │ predicate eval   │  │ Phase 1: in-memory   │
│ γ-dense edges│◄─┤ during traversal │  │   (rebuilt on load)  │
│ entry-point  │  │ • label bitmaps  │  │ Phase 3+: Postgres   │
│ greedy search│  │ • numeric ranges │  │   buffer pages + WAL │
└──────┬───────┘  └──────────────────┘  └──────────────────────┘
       │
       ▼
┌─────────────────────────────────────────────────────────────┐
│  Core (pure Rust, no Postgres deps — unit-testable)         │
│   • vector type / views over f32 (later f16, int8)          │
│   • distance kernels: L2², cosine, inner product (SIMD)     │
│   • quantization: RaBitQ codes + exact re-rank              │
│   • RRF fusion                                              │
└─────────────────────────────────────────────────────────────┘
```

### Layering principle

The **core** logic (distance, graph algorithms, filtering, fusion) is its own
crate, `brindle-core`, written as *pure Rust over plain slices* with no
`pgrx`/Postgres dependency at all. Only the **binding layer** — the `brindle`
extension crate — touches Postgres. This is deliberate:

- the hard algorithmic code is unit-testable with `cargo test -p brindle-core`
  (no `pg_config`, no database), and the crate boundary enforces the rule rather
  than convention,
- the SIMD hot loops can be benchmarked in isolation with `criterion`,
- the Postgres-specific surface stays thin and auditable.

## 4. Key technical decisions

| Decision | Choice | Rationale |
|---|---|---|
| Language / framework | **Rust + pgrx** | Same stack as pgvectorscale & VectorChord; memory safety in unsafe DB territory |
| Target Postgres | **16 / 17** (test matrix 14–17) | Current; pgrx supports all |
| Vector type | **Brindle's own `brindle_vector`**, laid out and spelled like pgvector's `vector`; `real[]` also indexable | Zero external dependencies, with interop kept through a matching text form and casts |
| Distance kernels | **Stable Rust the compiler can vectorize**: sums kept in 16 fixed lanes, since it may not reorder a plain float sum. Runtime-dispatched AVX is the next step | No nightly, no `unsafe`, and the same result on every machine |
| Index storage | **In-memory first**, native buffer/WAL later | Don't block the interesting algorithms on the hardest systems work |
| Filtering | **Indexed label + numeric-range predicates** first; arbitrary SQL pushdown is the research frontier | Achievable and honest; still a real improvement over post-filtering |
| Error handling | `Result` everywhere; `ereport`/`error!` at the boundary; **no `unwrap()` in hot paths** | Production-grade habits; project coding standard |

### On the vector type

Brindle defines its own type, `brindle_vector`: one varlena holding a dimension
count and the components as `f32`, so the distance kernels read the stored bytes
as a `&[f32]` with no copy or deserialization per comparison.

The alternative was to reuse pgvector's `vector` and declare pgvector a
prerequisite extension. That buys drop-in interop for the price of a hard
dependency: every install, CI job, and `cargo pgrx test` run would first have to
build pgvector for each Postgres major. Brindle's differentiator is
filter-aware search, not the type, so the type is not worth a dependency that
users cannot remove.

Interop is kept where it is cheap instead of free:

- the value layout matches pgvector's (`int16` dimension, two padding bytes,
  then the components), and the text form is pgvector's `[1,2,3]`, so
  `embedding::text::brindle_vector` moves a pgvector column over;
- the operators are the familiar ones — `<->` L2, `<#>` (negative) inner
  product, `<=>` cosine — so a query keeps its shape; within Brindle's access
  method each metric also gets its own strategy number (1, 2, 3), so one
  operator family can hold all three;
- casts run to and from `real[]`, which is itself indexable through
  `real_array_l2_ops` for data that already lives in arrays.

`brindle_vector` deliberately has no typmod: a column does not declare its
dimensions, and the index rejects a vector that disagrees with the ones already
in it. Adding `brindle_vector(3)` is a compatible change if column-level
enforcement turns out to be wanted.

An operator class carries the rest of the contract. Each one declares the metric
its index ranks by (`brindle_vector_l2_ops`, `_cosine_ops`, `_ip_ops`) and the
type it indexes, both as support functions the access method reads at build
time — a build has no scan key to take a strategy number from, and index
maintenance runs with a restricted `search_path`, so neither fact can be
recovered from the catalogs alone.

### On storage

The index lives in Postgres buffer pages, the way pgvector's HNSW does: a
metapage, one element tuple per row (heap TID, attribute row and vector inline),
and one fixed-capacity neighbor chunk per node per layer, on separate pages.
A scan searches the pages through the shared buffer cache — one copy for the
whole server, nothing decoded or held per backend — and an insert adds its node
and edges in place, each page change its own generic-WAL record, ordered so that
a crash at any point leaves a valid index. Build still constructs the graph in
memory, then lays it out onto pages and logs the fork once.

The algorithm is not duplicated to get there. Search and insert are written once
in the core, generic over a `GraphStore`/`GraphStoreMut` pair of traits; the
in-memory graph implements them over its arrays and the index implements them
over pages, so the core's own tests and recall checks exercise the same code a
query runs.

The layout, the locking rules and the WAL plan are specified in
[STORAGE.md](STORAGE.md). Two limits come with "a tuple fits on a page", the same
trade pgvector makes: at most 2000 indexed dimensions, and a layer-0 degree
(`2·m·γ`) of at most 1024. Writers are serialized by one heavyweight lock;
readers take none.

## 5. Module map

As built. A Cargo workspace of two crates: the repository root is the `brindle`
pgrx extension (the Postgres boundary — `cargo pgrx` runs from here), and
`crates/brindle-core` is the pure core it depends on.

```
crates/brindle-core/  # pure core: no pgrx, plain `cargo test -p brindle-core`
  src/
    distance.rs     # distance kernels + unit tests
    vector.rs       # metric selection / validation over slices
    hnsw.rs         # graph, build, layered search, γ-dense edges,
                    #   predicate-aware traversal, codec
    hnsw/build.rs   # building a whole graph, on one thread or several
    filter.rs       # predicate model: equality + numeric ranges, AND
    fusion.rs       # RRF over ranked lists
    quantize.rs     # RaBitQ (1-bit) and 8-bit scalar codes, distance
                    #   estimators, exact re-rank
  benches/          # criterion micro-benchmarks (distance, graph decode)
src/                # the extension: Postgres boundary only
  lib.rs            # pg_module_magic, extension entry, #[pg_extern] surface
  pg_vector.rs      # the brindle_vector type: layout, I/O, operators
  hybrid.rs         # brindle_hybrid(): vector + full-text ranks fused by RRF
  guc.rs            # session GUCs: brindle.ef_search
  index_am/
    mod.rs          # IndexAmRoutine wiring, ambuild, aminsert, vacuum
    opclass.rs      # operator classes: metric + indexed type
    options.rs      # per-index WITH (m, ef_construction, gamma, inline_attributes)
    scan.rs         # ambeginscan/amgettuple/amrescan/amendscan
    attrs.rs        # scan keys → predicate atoms; inline attribute rows
    page.rs         # the on-disk byte format: metapage, element tuples,
                    #   neighbor chunks, rows with no vector
    paged.rs        # buffer-manager storage: build layout, the paged
                    #   GraphStore, in-place insert, vacuum, generic WAL
    workers.rs      # how many threads a build may use, and their signals
benches/sql/        # SQL benchmarks run against a live index
tests/sql/          # SQL tests against a committed database
```

`quantize.rs` is the quantizer core only — nothing in the index stores or
searches codes yet. The paged layout is what makes that possible (codes resident,
full vectors fetched only to re-rank); the format it needs is STORAGE.md § 13. `hnsw.rs` is one
module, with only the parallel build split out of it; splitting the rest is worth
doing when it stops being navigable, not before.

## 6. Public SQL surface

```sql
-- Works today: distance functions over real[]
brindle_l2_distance(a real[], b real[])      -> real
brindle_cosine_distance(a real[], b real[])  -> real
brindle_inner_product(a real[], b real[])    -> real

-- Works today: the vector type, its operators, and an index whose
-- operator class picks the metric. Operator spelling is pgvector's:
-- `<->` L2, `<#>` (negative) inner product, `<=>` cosine.
CREATE TABLE docs (id int, embedding brindle_vector);
INSERT INTO docs VALUES (1, '[0.1,0.2,0.3]');   -- or ARRAY[...]::real[]
CREATE INDEX ON docs USING brindle (embedding brindle_vector_cosine_ops);
SELECT id FROM docs ORDER BY embedding <=> $1 LIMIT 10;

-- Works today: build/query knobs
CREATE INDEX ON docs USING brindle (embedding brindle_vector_cosine_ops)
  WITH (m = 16, ef_construction = 64, gamma = 1.0);
SET brindle.ef_search = 64;

-- Works today: filter-aware, with the predicate pushed into the traversal.
-- The filterable columns are key columns *after* the vector -- not INCLUDE, see
-- FILTERING.md § 3, which also lists the types they can have.
--
-- Note the operator class travels with the vector column and fixes the metric
-- for the whole index: this one is cosine, so the ORDER BY must use `<=>`.
CREATE TABLE listings (
    id int, tenant_id int, status text, price float8, embedding brindle_vector
);
CREATE INDEX ON listings
    USING brindle (embedding brindle_vector_cosine_ops, tenant_id, status, price);
SELECT id FROM listings
WHERE tenant_id = 42 AND status = 'active' AND price < 50
ORDER BY embedding <=> $1 LIMIT 10;

-- Works today: hybrid search. `brindle_hybrid` runs a vector search and a
-- Postgres full-text search over one table and fuses their ranks with RRF
-- (`fusion.rs`). It names the table and columns explicitly; the distance metric
-- is read from the vector column's index operator class, so the ORDER BY always
-- matches the index. `text_column` may be a `tsvector` or a raw text column.
-- It returns each row's id, fused score, and its rank within each source
-- (NULL when a source did not surface it), so you can see which signal carried
-- a result. Join the id back to your table to fetch documents.
CREATE TABLE docs (
    id int PRIMARY KEY, body text, tsv tsvector, embedding brindle_vector
);
CREATE INDEX ON docs USING brindle (embedding brindle_vector_cosine_ops);
SELECT d.id, h.score
FROM brindle_hybrid(
       relation      => 'docs',
       id_column     => 'id',
       vector_column => 'embedding',
       text_column   => 'tsv',
       query_text    => 'wireless headphones',
       query_vec     => $1,
       k             => 10,       -- rows returned (default 10)
       n             => NULL,     -- per-side depth before fusing (default max(4k, 40));
                                  --   the vector side is also capped by brindle.ef_search,
                                  --   so raise that GUC to realize a larger n
       rrf_k         => 60,       -- RRF damping constant (default 60)
       config        => NULL      -- text-search config (default: the database's)
     ) h
JOIN docs d ON d.id = h.id
ORDER BY h.score DESC;
```

`id_column` must be **unique** — fusion keys on the id, so two rows sharing one
would collapse into a single result.

## 7. Non-goals (scope discipline)

- **Not** trying to beat VectorChord/pgvectorscale on raw QPS or memory.
- **Not** building a from-scratch BM25 engine (use Postgres native FTS for the
  lexical side; BM25 quality is a possible later enhancement).
- **Not** a distributed system. Single-node Postgres extension.

Keeping these explicit prevents scope creep — the project's value is depth on
filtering + hybrid, not breadth.

## 8. Testing & validation strategy

- **Unit tests** (`cargo test -p brindle-core`) on pure core logic: distance
  correctness vs a naive reference, graph invariants, RRF math.
- **`pg_test`** integration tests (pgrx) for the SQL surface and the index AM.
- **Recall harness** (Phase 5): standard datasets (SIFT, GIST, a filtered
  benchmark), reporting recall@k vs QPS — *no performance claim ships without a
  reproducible number*.

See [ROADMAP.md](ROADMAP.md) for sequencing.
