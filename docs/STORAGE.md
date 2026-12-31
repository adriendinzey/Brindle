# Brindle — Durable Storage Layout

How a Brindle index lives in PostgreSQL's own storage: buffer pages, read through
the buffer manager, updated in place, and write-ahead logged.

This document is the **contract** for the storage implementation. Everything the
implementation needs to decide about *bytes on pages* is decided here; what is
left open is listed in [§ 12](#12-left-to-the-implementation).

Status: format version 4, and version 6 for indexes with attribute columns
([§ 14](#14-attributes-in-neighbor-lists-format-version-6)), are **implemented**
(`src/index_am/page.rs` for the bytes, `src/index_am/paged.rs` for the pages);
version 5, for quantized indexes
([§ 13](#13-quantized-indexes-format-version-5)), is specification only. The
interim blob format in [§ 2](#2-what-this-replaces) is gone.

---

## 1. Goals and non-goals

**Goals**

- The graph lives in the index relation's pages and is read through the buffer
  manager — no whole-index deserialization per scan.
- An insert touches only the pages it changes, so its cost (and its WAL volume)
  is proportional to the new node's edges, not to the index.
- Every page mutation can be wrapped in a WAL record, so the index is crash-safe
  and physical replicas see the same bytes.
- Readers never block, and never see a torn structure.
- The layout mirrors proven practice (pgvector's HNSW) wherever there is a
  choice. Brindle's novelty budget belongs to filter-aware search, not to page
  formats.

**Non-goals**

- Beating pgvector on raw build throughput or index size.
- Concurrent writers. Writers are serialized against each other from the start;
  making them concurrent is a later, isolated change ([§ 8.4](#84-why-writers-are-serialized)).
- Quantized codes in version 4. They need a different element tuple — there is
  no room for one in this layout — so they get their own format version,
  specified in [§ 13](#13-quantized-indexes-format-version-5).

---

## 2. What this replaces

The interim blob format (formerly `src/index_am/storage.rs`, removed when this
design was implemented) serialized the entire in-memory graph — every vector,
every adjacency list — into one opaque blob, split it across pages, and re-read
it whole whenever the copy a backend held was no longer current:

```
block 0   metapage: magic, version, blob length, generation
block 1   ┐
block 2   │  one byte stream, chunked at the page boundary:
  ...     │  [graph codec][node-id → heap-TID table][vectorless rows]
block N   ┘
```

Consequences, all of which this design exists to remove:

| | Interim (blob) | Paged |
|---|---|---|
| Scan startup | read the metapage; deserialize the whole index if this backend has no current copy | read the metapage |
| Scan working set | decoded copies per backend, bounded per backend by `brindle.cache_max_mb` — nothing bounds the total across connections | shared buffer cache, one copy for the server |
| Insert cost | O(index) CPU per write-back: load, mutate, write back. Once per transaction, and once more for each of these inside it — a query against this index, a statement planning a parallel scan, a write to a second brindle index | O(m · log n) page reads, O(m) page writes |
| Insert WAL | O(index) per write-back — a 4 MB index logs ~4 MB, and a single-row `INSERT` is a transaction | O(m) page images |
| Vacuum tombstone | rewrite the whole image | flip one byte on one page |
| Crash mid-write | image and metapage disagree → index unreadable until `REINDEX` | each record is atomic; worst case is a lost back-edge |
| Cross-backend writes | every reader re-checks the metapage generation, which every writer advances | invalidation is the buffer manager's |
| Reader/writer | one heavyweight lock over the whole image, held across the write-back rather than the transaction | readers take no heavyweight lock |
| Filter attributes | not persisted at all | inline in the element tuple |
| Indexable dimensions | any (up to the type's 16000) | ≤ 2000 ([§ 5](#5-sizing-and-limits)) |
| Max layer-0 degree | 2048 | 1024 ([§ 5](#5-sizing-and-limits)) |
| Inspectability | opaque bytes | ordinary line-pointer items |

The last two rows are the price. Both are consequences of "a tuple fits on a
page", they are the same trade pgvector makes, and both bounds sit well past the
useful range of the knobs (see [§ 5](#5-sizing-and-limits)).

---

## 3. Physical layout

Everything lives in the **main fork**. Unlogged indexes additionally get a
metapage-only **init fork** ([§ 9.4](#94-unlogged-indexes)).

Every page is a standard Postgres page: page header, line-pointer array, items
growing from the end, and 8 bytes of special space. Element and neighbor items
are added with `PageAddItem`, so an item's address is an ordinary
`(BlockNumber, OffsetNumber)` and external tooling (`pageinspect`) sees a
well-formed page. The metapage is the exception — it holds no items, keeping its
struct in the page's content area for the reason
[§ 3.2](#32-metapage-block-0-page-contents) gives.

```
                         ┌─────────────────────────────────────┐
  block 0                │ META      metapage (page contents)  │
                         ├─────────────────────────────────────┤
  block 1                │ ELEMENT   element tuples            │
  block 2                │ ELEMENT   (header, heap TID,        │
    ...                  │            attrs, vector)           │
                         ├─────────────────────────────────────┤
  block k                │ NEIGHBOR  neighbor chunks           │
    ...                  │           (one per node per layer)  │
                         └─────────────────────────────────────┘
```

Element tuples and neighbor chunks live on **separate pages**, tracked by two
insert pointers in the metapage. The separation costs at most one extra page on
a tiny index and buys three things: a sequential sweep of vectors (used by
vacuum, by build, and by the statistics a cleanup pass reports) reads no
adjacency bytes; an edge update never dirties a vector page; and vector pages
stay dense, which is what the distance loop scans.

### 3.1 Page special space

Every page, including the metapage, ends with:

```
offset size field
  0     4   next_free   BlockNumber — free-list link, InvalidBlockNumber if not free
  4     2   kind        1 = meta, 2 = element, 3 = neighbor,
                        4 = vector (version 5 only, § 13) — never 0
  6     2   page_id     0x4252 ('BR') — identifies the page as Brindle's
```

`page_id` is the same trick pgvector uses: it makes a page recognizable to
`pageinspect` and turns "we read a page from the wrong relation or fork" into a
loud error instead of a misparse. Every read of an element or neighbor page
validates `page_id` and `kind` before trusting the contents.

Two exceptions, both load-bearing:

- **Block 0 is validated in a fixed order** — magic, then version, then special
  space — never the other way round. A version-1 index has no special space at
  all ([§ 11](#11-migration-from-the-interim-format)), so a special-space check
  that ran first would read past the page end instead of producing the clean
  "rebuild this index" error.
- **An uninitialized page is not an error, and `PageIsNew` is tested first.**
  Relation extension is not transactional: `smgr` extends the file before any
  WAL record is written, so a crash *or an ordinary `ROLLBACK`* between the
  extension and the record leaves a zeroed block in the fork permanently. Every
  reader treats `PageIsNew` as an empty page and moves on; the allocator
  ([§ 7.4](#74-allocation-and-free-space)) treats it as a free page to
  initialize and reuse. A sweep that errored on one would turn a routine
  rollback into an unqueryable index. No page kind is numbered 0 for the same
  reason — a zeroed page must not be able to decode as a valid kind even if
  something checks the kind before the `PageIsNew` test.

### 3.2 Metapage (block 0, page contents)

The metapage is written into the page's content area — directly after the
standard header, at `PageGetContents`, with `pd_lower` marking its end — and
**not** as a line-pointer item. That is where the blob format puts its own metapage
and where pgvector puts its HNSW metapage, and it is what makes the version
check in [§ 11](#11-migration-from-the-interim-format) work: `magic` and
`version` land at the same page offsets (24 and 28) in both formats, so
version-2 code reading a version-1 index finds the field it needs at the
offset it expects, rather than dereferencing a line pointer that format
never wrote.

Fixed offsets, little-endian, exactly as the blob metapage and the graph codec
already store their scalars.

**The paged metapage is version 4, or 6 when neighbor lists carry attribute
values** ([§ 14](#14-attributes-in-neighbor-lists-format-version-6)); 5 is the
quantized layout ([§ 13](#13-quantized-indexes-format-version-5)). The blob format took 2 when it grew a
generation counter and 3 when it grew the table of rows that have attributes but
no vector, so a paged reader claiming either would find a 24-byte blob metapage
announcing the version it was looking for and parse 80 bytes out of it — which
is precisely the misparse the version field exists to prevent. The number has to
move whenever either format changes shape, and only one of them can hold a given
value; this design's number moves with the blob's until the blob is gone.

```
offset size field                notes
  0     4   magic               0x4252_4E44 "BRND"   ─┐ same offsets as the blob
  4     4   version             4, or 6 (§ 14)       ─┘ format, so the check works
  8     1   metric              Metric::code()
  9     1   flags               reserved, zero
 10     2   inline_attrs        0 in version 4 (§ 14)
 12     4   dim                 fixed by the first indexed vector, 0 while empty
 16     4   m                   build parameter
 20     4   ef_construction     build parameter
 24     4   gamma               f32 bits
 28     4   entry_block         entry point, InvalidBlockNumber when empty
 32     2   entry_offset
 34     2   entry_level         the entry point's layer = the graph's top layer
 36     4   element_insert_page block to try first for a new element tuple
 40     4   neighbor_insert_page
 44     4   free_head           head of the free-page chain, or InvalidBlockNumber
 48     8   node_count          hint, see below
 56     8   deleted_count       hint, see below
 64     8   seed                PRNG seed the index was built with
 72     8   rng_state           live PRNG state, advanced by each insert
                                (80 bytes)
```

There is deliberately no separate `max_layer`. The entry point is by
construction a node at the top layer — the core raises both together, in one
place — so a second field could only ever disagree with `entry_level`. Descent
starts at `entry_level`.

`m`, `ef_construction`, `gamma`, `metric`, `dim` and `seed` are written once at
build and never change — an `ALTER INDEX ... SET (...)` still takes effect only
at the next rebuild, exactly as today. The derived degree caps (`m_cap`,
`m0_cap`) and the level normalizer `ml` are **not** stored: they are recomputed
from `m` and `gamma` by the same core function that derives them at build time,
so a stored index and a fresh one can never disagree about them.

`rng_state` is stored because level assignment must survive a restart. The
version-1 codec serializes the graph's PRNG state for the same reason; the
metapage is where it lives now, and an insert advances it under the writer lock.

`node_count` and `deleted_count` are **hints**: they feed planner statistics and
the compaction trigger, and a crash may leave them one behind. They may
*schedule* work — when compaction is worth running, what to report to `ANALYZE` —
but they never decide a query's result. Nothing a correct answer depends on is
read from them; a count that has to be exact comes from a sweep of the element
pages ([§ 6.3](#63-sequential-sweep)), which is a vacuum and statistics path, not
a query one ([§ 6.2](#62-index-scan)).

### 3.3 Element tuple

One per indexed row. Holds everything traversal needs about a node except its
adjacency: the heap pointer it will return, the attributes a predicate is
evaluated against, and the vector a distance is computed from.

```
offset size field
  0     1   kind            1 = element
  1     1   flags           bit 0: deleted (tombstone)
  2     2   level           this node's top layer (0-based)
  4     2   dim
  6     2   attr_count
  8     4   heap_block      ┐ the heap TID this node answers with
 12     2   heap_offset     ┘
 14     2   reserved
 16    6·(level+1)  neighbor_ptr[]   (block, offset) of this node's neighbor
                                     chunk for each layer, layer 0 first
  ·     ·   padding to an 8-byte boundary
  ·    16·attr_count  attrs[]        tag u8, 7 bytes padding, 8-byte payload
                                     (Int i64 / Float f64 / Null)
  ·     4·dim         vector         f32 components, 8-byte aligned
```

Three deliberate choices:

- **The heap TID is inline.** Version 1 keeps a separate node-id → TID table,
  which forces every write path to keep two structures in step and makes
  compaction a renumbering exercise. Storing the TID in the tuple that owns it
  deletes that class of bug outright.
- **Attributes precede the vector.** Predicate-aware traversal rejects a
  non-matching node without reading its vector; putting the attribute row in the
  tuple's first cache lines keeps that rejection cheap. (Version 1's codec does
  not persist attributes at all — it carries a debug assertion that the graph
  reaching it has none. This format closes that gap, which is what lets
  filter-aware search survive a restart.)

  The 16-byte slot is twice what the value needs — three variants and an 8-byte
  payload — and buys a fixed stride with a naturally aligned payload, which is
  what keeps predicate evaluation a subscript rather than a parse. Attribute
  rows are a handful of values per node; the packing is not where this format's
  space goes.

  Text and `uuid` do not fit, so an `Int` slot holds SipHash-2-4 of their bytes
  under the key `brindle:attr-key`. The function and the key are part of this
  format: a build that hashed differently would find nothing in an older index.
  [FILTERING.md](FILTERING.md) § 3 lists what the other types are stored as.

  **Nothing stores an attribute *schema*.** Positions in the row are the index's
  own attribute order — the included columns as the catalog lists them — so the
  mapping lives in the index's tuple descriptor, which every path already has
  open. Storing a copy would create a second source of truth that `ALTER TABLE`
  could desynchronize.
- **The vector is 8-byte aligned** and stored as plain `f32`, so the distance
  kernels read page bytes directly as a `&[f32]` — no copy, no decode, matching
  how `brindle_vector` is already laid out in the heap.

A tombstoned element keeps its slot, its line pointer, and its edges forever;
see invariant I3.

### 3.4 Neighbor chunk

One per node **per layer**, allocated when the node is inserted. A node's chunk
for layer *L* is addressed directly by `neighbor_ptr[L]` in its element tuple,
so a hop costs one page read and no chain walk.

```
offset size field
  0     1   kind          2 = neighbors
  1     1   attr_count    0 in version 4 (§ 14)
  2     2   layer
  4     2   capacity      slots allocated: m0_cap at layer 0, m_cap above
  6     2   count         slots in use, count ≤ capacity
  8    6·capacity  entries[]   (block u32, offset u16) per neighbor —
                               the same 6-byte shape as ItemPointerData
```

The chunk is allocated at full `capacity` and never grows, so adding a back-edge
is a `count += 1` plus a 6-byte write inside one page (and the neighbor's
attribute values, in version 6), and pruning a full list
rewrites entries in place. That is what makes an edge update a single-page,
single-record change.

The 6-byte stride means every entry after the first is 4-byte misaligned — the
same reason `ItemPointerData` is spelled as three `uint16`s rather than a
`uint32` and a `uint16`. Decode entries bytewise; an aligned 32-bit load over
this array is undefined behavior, not an optimization.

Levels are geometrically distributed — a node reaches layer 1 with probability
`1/m`, so at `m = 16` about 15 nodes in 16 exist only at layer 0. The common node
therefore costs exactly one element tuple and one neighbor chunk.

---

## 4. Addressing

**A node's identity is the address of its element tuple: `(BlockNumber,
OffsetNumber)`.** There is no dense node-id space on disk, no id → address
directory, and no id → heap-TID table.

- Packed as a `u64` (`block << 16 | offset`) wherever a node must be hashed,
  compared, or put in a visited set. `InvalidBlockNumber` marks "no node".
- Stable for the life of the index: an element's line pointer is never reused
  while any neighbor list could still name it (invariant I3), so a stored
  neighbor pointer always resolves to a live element tuple. This is what allows
  readers to traverse without any lock beyond the page they are reading.
- Only a full compaction rewrites addresses, and it does so under an exclusive
  lock with nothing else in flight.

The pure core keeps its dense `usize` ids for the in-memory graph — that is an
in-memory detail and stays one. At the boundary between them the core sees an
opaque `NodeRef = u64` ([§ 6.1](#61-the-core-side-accessor)); the in-memory
implementation passes its own ids through it, and the paged implementation packs
addresses into it. Neither knows which the other uses.

---

## 5. Sizing and limits

On the default 8 kB build (`BLCKSZ = 8192`, `MAXALIGN = 8`):

```
page                       8192
− page header                24
− special space               8
− one line pointer            4
= largest single item      8156   (rounded down to MAXALIGN: 8152)
```

**Element tuple** = `16 + 6·(level+1)` → padded to 8 → `+ 16·attr_count + 4·dim`.

At level 0 with no attributes that leaves `(8152 − 24) / 4 = 2032` components,
so:

- **Maximum indexable dimensions: 2000.** Same limit pgvector's HNSW carries,
  and for the same reason. The `brindle_vector` type still accepts up to 16000;
  the cap applies to *indexing*.
- The check happens on the first vector indexed, not at `CREATE INDEX`: a column
  does not declare its width (the type has no typmod, and `real[]` carries none
  either), and `dim` is fixed by the first vector the build sees. So build and
  insert compute the exact tuple size — attributes and levels eat the same
  budget, 8 attributes ≈ 128 bytes ≈ 32 dimensions — and raise an error naming
  the dimension count and the limit if it does not fit. The headline number is
  the guidance; the size check is the rule.
- The size is checked at **level 21**, not at the level the row happens to
  draw. Otherwise a width that fits level 0 but not level 1 would fail one
  insert in `m` at random. A level is drawn with `P(level ≥ L) = m^-L`, so even
  at `m = 2` a node goes past level 21 about once in four million. That level is
  also the tallest a 2000-dimension element with no attributes fits at, so the
  headline limit is unchanged. On the rare draw past it, the row is refused and
  the advanced PRNG state is still saved, so the next insert draws a fresh
  level rather than repeating the failure.

**Neighbor chunk** = `8 + 6·capacity`, so a chunk fits while capacity ≤ 1357.

- **Maximum layer-0 degree: 1024** (down from 2048). The reloption validator's
  ceiling on `2·m·γ` moves to 1024, which still admits `m = 128, γ = 4` and
  `m = 64, γ = 8` — far denser than any useful setting, and 6152 bytes of
  neighbor chunk per node at that. A build that would exceed it is rejected at
  `CREATE INDEX` with the same message shape used today.

Refusing to let a neighbor list span pages is what keeps an edge update atomic
under one buffer lock and inside one WAL record. Chaining chunks would buy
degrees nobody wants and cost that guarantee.

---

## 6. Read paths

### 6.1 The core-side accessor

The traversal algorithm must not be written twice — once over `Vec`s and once
over pages — and it must not import `pgrx`. So the core gains a small
read-access trait, and search becomes generic over it:

```rust
// pure core, no pgrx
pub type NodeRef = u64;

pub trait GraphStore {
    type Error;

    fn params(&self) -> GraphParams;                 // metric, m, caps, dim, ...
    fn entry(&self) -> Option<(NodeRef, usize)>;     // entry point + its layer
    fn is_deleted(&self, node: NodeRef) -> Result<bool, Self::Error>;

    /// Replace `out` with `node`'s neighbors at `layer`.
    fn neighbors(&self, node: NodeRef, layer: usize, out: &mut Vec<NodeRef>)
        -> Result<(), Self::Error>;

    /// `neighbors`, and whether each one satisfies `predicate`, if the store can
    /// tell without visiting them (§ 14). The default leaves `verdicts` empty,
    /// and the search asks `attrs` instead.
    fn neighbors_with_verdicts(&self, node: NodeRef, layer: usize, predicate: &Predicate,
                               out: &mut Vec<NodeRef>, verdicts: &mut Vec<bool>)
        -> Result<(), Self::Error>;

    /// Distance from `query` to `node`'s vector.
    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, Self::Error>;

    /// `distance`, and whether `node` is deleted, if the store can tell from the
    /// same read. The default says `None`, and the search asks `is_deleted` about
    /// the nodes it keeps.
    fn distance_and_tombstone(&self, query: &[f32], node: NodeRef)
        -> Result<(f32, Option<bool>), Self::Error>;

    /// The same under `metric`, which need not be the graph's own. An insert under
    /// inner product asks for it (§ 7.2 step 2). The default copies the vector out.
    fn distance_under(&self, metric: Metric, query: &[f32], node: NodeRef)
        -> Result<(f32, Option<bool>), Self::Error>;

    /// Copy `node`'s vector into `out`, for when it must outlive the page pin.
    fn load_vector(&self, node: NodeRef, out: &mut Vec<f32>) -> Result<(), Self::Error>;

    /// Replace `out` with `node`'s attribute row (empty if it has none).
    fn attrs(&self, node: NodeRef, out: &mut Vec<AttrValue>) -> Result<(), Self::Error>;
}
```

The graph search takes `&impl GraphStore` instead of `&self`. The existing
in-memory `Hnsw` implements the trait over its own arrays, so its unit tests,
recall tests and benchmarks keep running unchanged with no database in sight;
the boundary implements it over buffer pages.

`distance` returns a number rather than lending out a `&[f32]` on purpose: the
paged implementation pins a buffer, computes the distance against the page bytes
in place, and unpins before returning. Lending the slice would push buffer-pin
lifetimes into generic core code, and copying the vector out would allocate per
comparison — the one thing the distance path must never do. Callers pass scratch
buffers (`out`) in for the same reason.

`load_vector` is the deliberate escape hatch, and the neighbor-selection
heuristic is why it exists: that heuristic compares candidates *to each other*,
not just to the query, so it needs one node's vector to outlive the page pin on
another's. The pattern is copy a vector into a scratch buffer, then
`distance(&scratch, other)` against the page bytes of the other.

Be honest about what that costs on paged storage. Recomputing a full neighbor
list after a prune copies its base once and compares down the list — one copy
per pass. The selection heuristic does not: its base changes with every
candidate it examines, so it is one `load_vector` per candidate, bounded by
`ef_construction`, at every layer of every insert. That is the most expensive
thing in this design that the interim format got for free, and it is the first
thing to measure once inserts run on pages.

### 6.1.1 The write side

The read trait is not enough. Insert has to run the same descent, layer search
and neighbor-selection heuristic the in-memory build runs — those are private
helpers on the graph today — and then write edges back. Without a mutable
counterpart the boundary would have to reimplement all three, which is exactly
the duplication this section exists to prevent, and the surest way to break
invariant I10.

```rust
pub trait GraphStoreMut: GraphStore {
    /// What the boundary needs to store beside a node and the core never reads
    /// — the heap TID for the paged store, `()` for the in-memory one.
    type Payload;

    /// Draw the next node's level from the index's persistent PRNG, advancing it.
    fn next_level(&mut self) -> Result<usize, Self::Error>;

    /// Reserve a node at `level` with its vector, attribute row and payload,
    /// together with an empty neighbor list per layer. The store decides the
    /// physical write order (see § 7.2 step 3); on return the node exists and
    /// nothing references it yet.
    fn add_node(&mut self, level: usize, vector: &[f32], attrs: &[AttrValue],
                payload: Self::Payload) -> Result<NodeRef, Self::Error>;

    /// Replace `node`'s neighbor list at `layer`. The only edge-write primitive:
    /// adding a back-edge and pruning a full list are both this call.
    fn set_neighbors(&mut self, node: NodeRef, layer: usize, neighbors: &[NodeRef])
        -> Result<(), Self::Error>;

    /// Make `node` the entry point at `level`. Only ever raises the top layer.
    fn set_entry(&mut self, node: NodeRef, level: usize) -> Result<(), Self::Error>;

    /// Set or clear a node's tombstone.
    fn set_deleted(&mut self, node: NodeRef, deleted: bool) -> Result<(), Self::Error>;
}
```

Insert becomes a core free function over the pair:

```rust
pub fn insert_into<S: GraphStoreMut>(store: &mut S, vector: &[f32],
                                     attrs: &[AttrValue], payload: S::Payload)
    -> Result<NodeRef, S::Error>
where
    S::Error: From<HnswError>;
```

The bound is not incidental: the algorithm rejects an empty vector or a
dimension mismatch on its own account, before it ever calls the store, so the
error type has to carry `HnswError` as well as the store's. The generic search
needs the same bound. It carries level assignment, descent, layer search,
neighbor selection and back-edge pruning. `Hnsw::insert` becomes a thin wrapper over it, so the core's
own tests, recall checks and benchmarks keep running against the in-memory
implementation unchanged.

Note what this means for sequencing: **this is a change to the pure core, not
only to the boundary.** The algorithm is untouched — what changes is that it
reads and writes through a trait instead of through its own fields — but the
edit lands in `crates/brindle-core/src/hnsw.rs`, and the storage implementation
has to budget for it.

The core stays `pgrx`-free throughout: `NodeRef` is an opaque `u64`, `Payload`
is an associated type the core never inspects, and nothing in either trait
mentions a buffer, a page or a relation.

### 6.2 Index scan

1. `ambeginscan` reads the metapage once: parameters, entry point and its
   `entry_level`, `node_count`, `deleted_count`. Nothing else is read, and
   nothing is cached across scans.
2. `amrescan` runs the layered search against the paged `GraphStore`. Each hop
   is: read the neighbor chunk (one page), then for each neighbor read its
   element tuple (one page) to compute a distance and see whether it is deleted,
   both under one pin. A filtered search tests the predicate before the distance,
   on the values beside the neighbor's address where the index keeps them
   ([§ 14](#14-attributes-in-neighbor-lists-format-version-6)) and on the element
   tuple where it does not.
3. `amgettuple` returns the heap TID stored inline in the element tuple the
   search already visited.

A scan takes a snapshot of the entry point at its start and does not re-read it.
A concurrent insert that moves the entry point is invisible to an in-flight
scan; the result is an approximate search that started one node off, which is
within what an approximate index promises.

An earlier version of this section specified a scan that widened its budget and
re-searched until the executor stopped asking, backed by an exhaustive sweep so
that an unfiltered `ORDER BY` returned *every* row. **That behavior is gone**,
and the reasoning behind removing it belongs here, because this document is the
spec a storage implementation will follow.

Widening broke ordering. A wider graph search is not a superset of a narrower
one, so re-searching could turn up a row nearer than one already handed to the
executor — and because `amcanorderbyop` makes the planner delete its own sort,
nothing downstream repairs that. A scan now runs **one** search at
`brindle.ef_search`, returns those rows in distance order, and ends, yielding at
most `ef_search` rows.

What that changes for storage:

- **No exhaustive fallback ends a scan.** The sequential sweep
  ([§ 6.3](#63-sequential-sweep)) is still needed for vacuum and for the
  statistics a cleanup pass reports, but it is no longer a query path.
- **The live-count hint is no longer load-bearing for correctness.** It mattered
  because an understated count silently dropped rows from a scan that had
  promised completeness. With no such promise, `deleted_count` and `node_count`
  ([§ 3.2](#32-metapage-block-0-page-contents)) are hints for planning and
  vacuum decisions, where staleness costs accuracy rather than rows.
- **A stale counter can no longer turn a `LIMIT 10` into a full index scan.**
  The O(index) query path this section used to justify is gone.

Reintroducing a widening loop would reintroduce the ordering bug. If completeness
is wanted back, it belongs behind an opt-in mode that documents its ordering as
relaxed — not in the default scan path.

### 6.3 Sequential sweep

Two paths need every element and no adjacency: vacuum, and the statistics a
cleanup pass reports. (A third, the exhaustive fallback that used to end a
widening scan, is gone — see [§ 6.2](#62-index-scan).) Both
sweep element pages in block order, and per page walk line pointers
1..`PageGetMaxOffsetNumber`, skipping items whose `kind` is not `ELEMENT` and
skipping `PageIsNew` pages entirely ([§ 3.1](#31-page-special-space)). Sweeping
is sequential I/O over exactly the vector bytes, which is why elements and
neighbor chunks are on separate pages.

A sweep is the authoritative source for counts and for the live set; the metapage
counters are hints. Since [§ 6.2](#62-index-scan) no longer has a query depending
on either, the distinction now matters for vacuum and statistics rather than for
whether an answer is right.

---

## 7. Write paths

### 7.1 Build

Build stays a two-phase operation, because a bulk build in memory produces a
better graph far faster than incremental page updates would, and because it is
what the code does today:

1. Scan the heap and build the graph in memory. Rows past the first 1000 are
   linked 512 at a time. With parallelism allowed, threads of this backend help
   (`max_parallel_maintenance_workers` of them, and never more than
   `max_parallel_workers` or the table's own `parallel_workers`). The graph is
   the same with any number of them, or none. Threads only read the graph and
   compute; everything that touches Postgres, this scan and every pass below
   included, stays on the backend's own thread.
   `crates/brindle-core/src/hnsw/build.rs` has the details.
2. **Layout pass:** walk nodes in id order, assigning each an element-tuple
   address by filling element pages sequentially, and each of its layers a
   neighbor-chunk address by filling neighbor pages sequentially. Record the
   id → address map in a `Vec<u64>` indexed by id. This pass computes addresses
   only; no page is written.
3. **Write pass:** emit element tuples and neighbor chunks, translating ids to
   addresses through the map. Pages are filled and released in order.
4. Write the metapage (parameters, entry point, counts, insert pointers, PRNG
   state) last.
5. WAL-log the fork with `log_newpage_range`, as the build path already does.

The build still holds the whole graph in memory, unchanged from today. Until the graph is
finished it also holds each link's distance and which links the selection rule has already
judged, about 140 bytes a row at `m = 16`, so that pruning a list does not start over. Under
inner product a list whose rows differ in length is chosen by two rules (§ 7.2 step 2), and
is judged afresh every time. Making build spill to disk under `maintenance_work_mem` is a
separate, later concern.

`ambuildempty` writes a metapage-only image (no elements, entry point invalid)
to the init fork.

### 7.2 Insert

Under the writer lock ([§ 8](#8-concurrency)), and reading the graph through the
paged `GraphStore`:

1. Read the metapage: parameters, entry point and its `entry_level`, insert
   pointers, PRNG state. Assign the new node's level from the PRNG; write the
   advanced state back with the metapage update in step 6.
2. Run the normal HNSW descent and layer searches to select the new node's
   neighbors at every layer ≤ its level. This is page reads only. The vectors,
   tombstones and (in version 6) attribute rows read here are kept until the
   insert ends, because steps 2 and
   4 go on to compare the same nodes with each other many times over: about
   16 000 distances among 1 700 nodes at `m = 16`. The writer lock is what makes
   that safe — no tombstone can change under it — so a scan must not do the same.
   If the search meets rows with the same vector, the insert also follows their links to the
   one with the nearest id, at most 256 per layer, and considers that one's neighbors too.
   Only that row and those next to it will link back.
   Under inner product, if the rows it meets are not all as long as the new one, it searches
   a second time by L2, and up to three quarters of each list come from the first search and
   the rest from the second. The two read about 3 000 nodes. Lists that are pruned in step 4
   are divided in the same way. Nothing on a page says which links are which.
3. Allocate and write the node (`add_node`): one **empty** neighbor chunk per
   layer, then the element tuple naming them (heap TID, attributes, vector,
   `neighbor_ptr[]`). Chunks before the element that points at them, so a write
   split across several records never leaves an element naming a chunk that
   does not exist. Then fill the node's own outgoing edges with `set_neighbors`
   per layer. **Nothing points at the new node yet**, so every prefix of this
   sequence is unreachable garbage rather than a broken graph.
4. For each selected neighbor, add the back-edge: read its chunk under a share
   lock, and if `count < capacity` write the entry under an exclusive lock. If
   the chunk is full, run the same pruning heuristic the in-memory build uses —
   which needs distances, so the candidate vectors are read *before* the
   exclusive lock is taken — then rewrite the list. One page, one record, per
   back-edge.
5. If the new node's level exceeds the current `entry_level`, update the
   metapage's entry point and `entry_level` together — they are one fact.
6. Update the metapage: `node_count`, insert pointers, PRNG state (folded into
   step 5's write when both happen).

Ordering matters and is an invariant (I5): the element and its outgoing edges
are durable before any back-edge names it, and the entry point moves last. A
crash between steps therefore leaves either a node nothing points to — dead
weight until vacuum, no wrong answers — or a node with fewer in-edges than
intended, which costs a little recall and nothing else.

An insert whose transaction later aborts leaves its element in the index. That
is ordinary Postgres index behavior: the scan returns the TID, the executor
finds the heap tuple invisible and discards it, and vacuum tombstones the node
in due course.

### 7.3 Delete and vacuum

Tombstoning is now page-local: find the element (vacuum is already sweeping
them), set `flags` bit 0, log the page. One byte, one page, one record, versus a
whole-image rewrite today. The guarantee is unchanged — a tombstoned node still
routes traffic and is never returned — and so is the reason it exists: a node
must stop naming a heap slot before vacuum may recycle it.

Space reclamation (compacting away tombstoned elements, unlinking their chunks,
threading emptied pages onto `free_head` and reporting them to the free space
map) is a separate task and is not specified here. The layout supports it: page
kinds and the free-list link are in the special space, and `free_head` is in the
metapage.

### 7.4 Allocation and free space

A new item goes on the insert page for its kind (`element_insert_page` /
`neighbor_insert_page`) if it fits. Compare against `MAXALIGN(item_size)`, not
the raw size: `PageAddItem` aligns every item, and `PageGetFreeSpace` has
already subtracted the line pointer the item will need, so the aligned size is
the honest comparison. Otherwise: reuse a page from `free_head` if the chain is
non-empty, else extend the relation; initialize it with the right `kind`; make
it the new insert pointer.

An uninitialized page needs no search. Extension appends, so the only blocks
that can be `PageIsNew` are at the tail of the fork, left by an extension whose
record never landed. The implementation reuses one only when an insert pointer
names it, and initializes it then. A zeroed block that no pointer names stays
zeroed: every reader skips it ([§ 3.1](#31-page-special-space)), and the next
extension appends past it. That wastes a page after a crash at the wrong
moment, never correctness. Reclaiming such blocks is left to compaction.

**Extension does not take the extension lock for you.** The `P_NEW` path of
`ReadBufferExtended` passes `EB_SKIP_EXTENSION_LOCK` — it is documented in
`bufmgr.c` as a backwards-compatibility path — so what actually keeps two
backends from extending at once here is brindle's own writer serialization
([§ 8.3](#83-writers)), nothing in the buffer manager. The implementation
extends through `P_NEW` under that lock. Moving to `ExtendBufferedRel`, which
takes the extension lock and scales better, is a hard prerequisite of ever
relaxing [§ 8.4](#84-why-writers-are-serialized): concurrent writers without a
real extension interlock corrupt the fork. A reader never extends: a pointer
naming `InvalidBlockNumber`, which the buffer manager reads as `P_NEW`, is
refused as corrupt.

`free_head` has no producer until compaction lands ([§ 7.3](#73-delete-and-vacuum))
— today the chain is always empty and the branch is dead. It is specified now so
that reclamation does not have to change the metapage format later.

Insert pointers are hints like the counters — a stale one costs a wasted page,
never correctness.

---

## 8. Concurrency

### 8.1 The rule

> **Every path holds at most one buffer content lock at a time.**

The single exception is a WAL record covering several buffers, which locks them
in **ascending block-number order** ([§ 9.2](#92-what-each-record-covers)).

That rule is the whole deadlock argument: a reader never waits for a lock while
holding one, so no cycle can form. It is why step 4 of the insert path reads a
neighbor's candidates under a share lock, releases, computes, and only then
takes the exclusive lock — rather than reading vectors while holding the chunk
locked.

### 8.2 Readers

Scans take **no** heavyweight lock. They take a share content lock on one page,
read what they need (a neighbor list, or a distance and a tombstone), and release it.
Every pointer they follow resolves (I3), and every list they read is internally
consistent because it is written under an exclusive lock on the same page. What
a reader may see is a *stale* graph — a node whose back-edges are still being
added, an entry point that has since moved — which an approximate index is
entitled to.

### 8.3 Writers

Inserts and vacuum take an `ExclusiveLock` on a designated page-lock block
(block 0 — the same heavyweight lock the interim format uses to arbitrate the
whole image, kept only as a writer mutex). It is held for the duration of one
insert or one vacuum pass.

Note the asymmetry: an insert holds it for a handful of page reads and writes,
but a vacuum pass holds it across a full sequential sweep of every element page,
blocking every `INSERT` on the table for that long. That is no worse than today,
where vacuum rewrites the entire image under the same lock, and it is a bounded
sequential scan rather than a rewrite — but it is a real cost, and it is the
second reason (after insert concurrency) to revisit [§ 8.4](#84-why-writers-are-serialized).

### 8.4 Why writers are serialized

Concurrent inserts into an HNSW graph need per-element locking, a link/unlink
protocol, and an entry-point interlock — a body of work with its own failure
modes, and one that would land in the same change as the page format itself.
Serializing writers keeps this change auditable and makes both the deadlock
argument and the crash argument one paragraph each.

What it costs: concurrent `INSERT`s into an indexed table queue behind each
other. What it does not cost: reads, which were previously blocked by the image
lock and now are not, and insert *latency*, which drops from O(index) to
O(m · log n) page reads.

Relaxing this later is a self-contained change — it touches the locking rules,
not the byte layout — and is the natural next storage task after WAL.

---

## 9. WAL and recovery

Generic WAL (`GenericXLogStart` / `GenericXLogRegisterBuffer` /
`GenericXLogFinish`) is the mechanism. It logs page deltas for arbitrary page
changes with no custom resource manager, and it is the supported route for an
extension.

### 9.1 The constraint that shapes everything

**A generic WAL record covers at most 4 buffers** (`MAX_GENERIC_XLOG_PAGES`).
An insert can touch far more than 4 pages, so an insert is not one atomic
record. It is a *sequence* of records, each atomic on its own, ordered so that
every prefix of the sequence leaves a valid index. That is exactly what the
ordering invariant (I5) buys.

### 9.2 What each record covers

| Record | Buffers | Atomic because |
|---|---|---|
| New node: empty chunks, then the element naming them, then its own edges | ≤ 4 (split by page when more) | nothing references them yet, so a partial write is unreachable garbage |
| One back-edge added or a list pruned | 1 | a neighbor list only ever changes within its own page |
| Entry-point / metapage update | 1 | last, and only after the element it names is durable |
| Tombstone flip | 1 | one byte in one element tuple |
| Build | whole fork via `log_newpage_range` | the relfilenode is not yet visible |

Buffers registered in one record are locked in ascending block order, per
[§ 8.1](#81-the-rule).

One mechanical rule belongs here rather than with the call sequences in
[§ 12](#12-left-to-the-implementation), because getting it wrong is a
correctness bug and not a style one: a **newly initialized page must be
registered with `GENERIC_XLOG_FULL_IMAGE`.** Generic WAL logs the delta between
the page as it was at registration and as it is at finish, so a page that was
`PageInit`ed *before* being registered replays onto a zeroed block during
recovery and loses its header. Every allocation path in
[§ 7.4](#74-allocation-and-free-space) hits this.

### 9.3 Recovery

- **Nothing is cached across transactions**, so recovery rebuilds nothing.
  Parameters, entry point and counters are re-read from the metapage on the next
  scan; the only per-scan state is the entry-point snapshot taken at
  `ambeginscan`.
- After a crash mid-insert, the possible states are: no element (record 1 never
  landed); an element nothing points to (records 2+ never landed); an element
  with some back-edges; or a complete insert whose metapage counter is one
  behind. Every one of them is a valid, queryable index — which is why the
  counters are specified as hints and the sweeps as authoritative.
- The failure mode the interim format has here — a torn whole-image rewrite that
  leaves the metapage's declared length disagreeing with the pages, making the
  index unreadable until `REINDEX` — has no analogue in this design. There is no
  global length to disagree with.

### 9.4 Unlogged indexes

No special-casing is needed on the insert path: `GenericXLogStart` records
`RelationNeedsWAL(relation)` and `GenericXLogFinish` skips the WAL record (while
still dirtying the buffers) when it is false, so one code path serves both
persistences.

The init fork is the exception that must be logged whatever the relation's
persistence, because it is what seeds a valid, empty index after a crash resets
the main fork. `ambuildempty` writes the metapage-only image there and logs it —
the distinction the build path already draws today.

---

## 10. Invariants

Testable statements the implementation must uphold. These are the assertions the
storage tests should be written against.

- **I1** Block 0 is the metapage, has `kind = META`, and carries magic `BRND`
  and the format version. Every read validates both before trusting a byte.
- **I2** Every *initialized* page carries `page_id = 0x4252` and a `kind`; every
  item carries a `kind` byte matching its page. A mismatch is an error, never a
  reinterpretation. A `PageIsNew` block is not a mismatch — extension is not
  transactional, so a zeroed block is a legal state that readers skip and the
  allocator reuses.
- **I2b** Block 0 is checked magic-then-version-then-special-space, so a
  version-1 index produces a clean error instead of an out-of-page read.
- **I3** An element's `(block, offset)` is stable for the life of the index. A
  line pointer is never reused, and a tombstoned element is never removed, while
  any neighbor list could still name it. Only compaction under an exclusive lock
  may break this, and it rewrites every referrer in the same operation.
- **I4** Every pointer in a neighbor chunk resolves to an element tuple with
  `kind = ELEMENT` on a page with `kind = ELEMENT`.
- **I5** An element tuple and its outgoing chunks are durable before any
  back-edge names it; the metapage entry point is updated last and never names
  an element that is not yet durable.
- **I6** `count ≤ capacity` in every chunk, and `capacity` equals the layer's
  derived cap (`m0_cap` at layer 0, `m_cap` above) for the index's `m` and `γ`.
- **I7** Every item fits its page: no element tuple or neighbor chunk spans
  pages, and the metapage struct fits the content area. Build and insert verify
  the size and error before writing.
- **I8** `node_count` and `deleted_count` are hints: they may schedule work —
  when to compact, what to report to `ANALYZE` — but never decide a query's
  result. A stale counter costs accuracy in a plan or an extra pass in vacuum,
  never a wrong answer. (This invariant used to require a scan to sweep the
  element pages before declaring itself drained, back when an unfiltered
  `ORDER BY` promised every row. A scan no longer promises that, and must not
  sweep: see [§ 6.2](#62-index-scan).)
- **I8b** `entry_level` is the level of the node `entry_block`/`entry_offset`
  names, and every element's `dim` equals the metapage's. Both are redundant by
  construction and are checked on read, not trusted.
- **I9** No path holds two buffer content locks except within a single WAL
  record, where buffers are locked in ascending block order.
- **I10** A scan's results and recall are unchanged from the in-memory
  implementation for the same graph — the layout changes where bytes live, never
  which node is nearest.

A quantized index restates I10 and adds I11–I13 ([§ 13.9](#139-invariants)). An
index with attribute values in its neighbor lists adds I14 and I15
([§ 14.4](#144-invariants)).

---

## 11. Migration from the interim format

**There is no in-place upgrade. An index built by the interim format must be
rebuilt with `REINDEX`.**

- The metapage's `version` field is what detects it: an index in an older format
  fails with an error naming the format it was written in and telling the user to
  `REINDEX INDEX <name>` (or `REINDEX TABLE`), rather than misparsing a blob as a
  metapage. The blob format is at 3 and this design takes 4 — every format that
  has ever been written needs its own number, or the check silently passes on the
  wrong layout.
- That check works only because the two formats agree on where to look, which is
  why [§ 3.2](#32-metapage-block-0-page-contents) keeps the metapage in the page
  content area rather than making it a line-pointer item: `magic` and `version`
  sit at page offsets 24 and 28 in both. A version-1 page has no line pointers
  and no special space, so a version-2 reader that consulted either one first
  would read past the end of the page instead of reporting the version — which
  is why the read order in [§ 3.1](#31-page-special-space) is an invariant (I2b)
  and not a suggestion.
- Writing a converter was considered and rejected: it would have to reconstruct
  a graph from a format that is about to be deleted, for an extension that has
  not shipped a release. `REINDEX` produces a better graph anyway.
- The changelog entry for the release carrying this format must say so plainly,
  since it is a user-visible operational step.

What disappears with the blob: the whole-index encode/decode framing, the
node-id → heap-TID table (heap TIDs are inline now), the whole-image rewrite on
insert, and the read lock scans took over the image. The graph's own
`to_bytes`/`from_bytes` codec is not part of this — it is useful for tests and
debugging, and keeping or dropping it is the implementation's call.

**What does not disappear: the rows that have attributes but no vector.** A
`NULL` embedding cannot be placed in the graph or ranked, but this index is not
registered as partial, so PostgreSQL believes it covers every row in the table —
and an unordered index scan that omits those rows returns fewer rows than a
sequential scan of the same query. That is a wrong answer, not a recall trade.
A zero vector under cosine is in the same position: it has no direction, so no
distance to anything. The blob format carries such rows in a third section beside
the graph; this design must give them a home of its own (their own page chain is
the obvious one, since nothing addresses them by node id). Where they live is the
implementation's call; that they live somewhere is not.

**Where they live:** on element pages, as a third item kind (`3 = unrankable`)
beside element tuples. Nothing addresses them, so they need no chain of their
own and no metapage field; and the two paths that must see them — the unordered
scan and vacuum — already sweep element pages ([§ 6.3](#63-sequential-sweep)).
Their header reuses the element tuple's offsets for the fields they share, so
the tombstone is the same bit:

```
offset size field
  0     1   kind          3 = unrankable
  1     1   flags         bit 0: deleted (tombstone), as in an element tuple
  2     4   reserved
  6     2   attr_count
  8     4   heap_block    ┐ the heap TID
 12     2   heap_offset   ┘
 14     2   reserved
 16  16·attr_count  attrs[]   the element tuple's 16-byte slots
```

Vacuum tombstones one exactly as it does an element; it is never returned again
and, like a tombstoned element, keeps its slot until compaction exists. Element
pages therefore hold two item kinds, and I2's "every item carries a `kind`
matching its page" reads as: an element page holds kinds 1 and 3.

---

## 12. Left to the implementation

Deliberately not decided here, because they are code-shaped, not format-shaped:

- The exact `pg_sys` call sequences for buffer read/lock/mark-dirty and
  `PageAddItem`, and where a pgrx-side RAII wrapper is worth having to guarantee
  pins and locks are released on the error paths.
- Whether the paged `GraphStore` keeps a one-entry page cache (the last element
  page read) — a natural win, since neighbors written together tend to share a
  page, and a pure optimization with no format implications.
- Whether the layout pass ([§ 7.1](#71-build)) packs elements by insertion order
  or by layer. Insertion order is the obvious starting point; anything better is
  a measurable question, not a design one.
- The compaction trigger and the free-page reclamation policy (a later task
  owns them; the layout supports both).

---

## 13. Quantized indexes (format version 5)

An index built with `quantization = 'rabitq'` stores a 1-bit RaBitQ code for
every vector (`crates/brindle-core/src/quantize.rs`) and searches on the codes.
Everything in §§ 3–12 still holds unless this section says otherwise. Indexes
built without the option keep format version 4, byte for byte.

### 13.1 Why the layout has to change

Search spends its time scoring neighbors: for each hop it reads one neighbor
chunk, then one element tuple per neighbor ([§ 6.2](#62-index-scan)). The pages
it touches are the neighbor pages and the element pages, and at 768 dimensions
an element tuple is almost all vector — two of them fill a page.

A code is meant to replace that vector during search. That only saves
anything if the code sits on a page *without* the vector: a code stored beside
its vector still makes search read the vector's page. So in version 5 the full
vector moves out of the element tuple to a page of its own, and the code takes
its place. Search then reads small element tuples (code, attributes, pointers);
the full vector is read only to re-rank the final candidates.

What this changes, per row, at `m = 16`, `gamma = 1`, level 0, no attributes.
"Search reads" is element pages plus layer-0 neighbor pages — the pages a graph
walk can touch. Page counts include line pointers and page fill:

| dim | element tuple, v4 → v5 | search reads per row, v4 → v5 | whole index, v4 → v5 |
|---|---|---|---|
| 128 | 536 B → 64 B | 751 B → 273 B (2.8× less) | 751 B → 819 B (+9%) |
| 768 | 3096 B → 144 B | 4301 B → 354 B (12× less) | 4301 B → 4450 B (+3.5%) |
| 1536 | 6168 B → 240 B | 8397 B → 453 B (19× less) | 8397 B → 8645 B (+3%) |

At a million 768-d rows, these pages come to 4.0 GiB in version 4 and 0.33 GiB
in version 5, so the graph walk can run from memory at sizes where version 4
reads from disk. The index on disk grows by 3–9%: the vectors are all still
there, and the codes are extra.

The ratio shrinks as neighbor chunks grow, because only the element tuple gets
smaller: at 768-d it is 8× at `gamma = 2`, 5× at `gamma = 4` and 3× at
`gamma = 8`, and about 9× with 8 filter attributes.

What quantization costs:

- **Each search does more work, not less.** Codes are less accurate than
  vectors, so a version-5 search walks a wider beam ([§ 13.5](#135-search)) and
  scores more tuples: 1.6–2.3× as many as version 4 at a beam factor of 3, and
  up to about 7× at a factor of 20 (§ 13.5's table). The tuples are small and dense, so far more
  of them stay in the buffer cache. Each code is also cheaper to score than a
  full vector, so the net effect on an index that already fits in memory is
  not known until it is measured.
- **It does not avoid the vectors.** Every query re-scores its whole beam from
  vector pages — `ef_search × beam_factor` random reads, 192 at an `ef_search`
  of 64 and a factor of 3 — and those pages are as large as version 4's.

Quantization is meant for indexes whose version-4 search pages do not fit in
memory and whose version-5 pages do. For an index that is already cached, it
is expected to be no faster, and possibly slower.

Layouts considered and rejected:

- *Code beside the vector in the element tuple.* Reading the code still reads
  the vector's page, so search touches as many bytes as before.
- *Codes on their own pages, each neighbor entry pointing at its code.* Neighbor
  entries double to 12 bytes, every back-edge write copies a second address, and
  a filtered search still reads the element tuple for its attributes, so each
  neighbor costs two tuples.
- *Each neighbor's code copied into the neighbor chunk.* One page would score a
  whole hop, but every code is stored about 2·m times, so the index grows instead
  of shrinking, and at 2000 dimensions a default layer-0 chunk (32 × 274 bytes)
  no longer fits on a page.
- *No vectors in the index at all; re-rank from the table.* The index would
  shrink instead of growing. But insert's neighbor selection needs exact
  distances, so `aminsert` would have to fetch other rows from the table, and a
  768-d `brindle_vector` (3 KB) is stored out of line by TOAST, so every
  re-ranked row would mean fetching and detoasting a table tuple. Worth
  revisiting if index size matters more than insert cost.

### 13.2 Turning it on

A per-index option, `quantization`, with values `none` (default) and `rabitq`.
Like `m` and `gamma` ([§ 3.2](#32-metapage-block-0-page-contents)), it is read
when the index is built and never again: `ALTER INDEX ... SET (quantization = ...)`
takes effect at the next `REINDEX`. It works with every metric.

### 13.3 Layout

**Metapage.** The version-4 struct, then a quantizer section, still in the
page's content area ([§ 3.2](#32-metapage-block-0-page-contents)):

```
offset size field                notes
  0    80   (version-4 struct)   version = 5
 80     1   quant_kind          1 = RaBitQ (0 never appears in version 5)
 81     1   quant_bits          1; room for B-bit codes
 82     2   reserved
 84     4   code_len            bytes per code, checked against the length
                                quant_kind, quant_bits and dim imply
 88     4   vector_insert_page  block to try first for a new vector item
 92     4   reserved
 96     8   quant_seed          rotation seed (`Rabitq::DEFAULT_SEED` at build)
104   4·dim centroid            f32, written once dim is known (§ 13.4)
```

The metapage's `pd_lower` is `24 + 104 + 4·dim`, so it covers the centroid.
This matters for crash safety, not just tidiness: WAL treats the bytes between
`pd_lower` and `pd_upper` as unused and does not log them, so a centroid past
`pd_lower` would come back as zeros after recovery or on a standby, silently
mismatching every code.

This is the tightest fit in version 5, so the build's size check
([§ 5](#5-sizing-and-limits), I7) includes it: `104 + 4·dim` must fit the
metapage's content area — 8160 bytes on the 8 kB build, which allows up to 2014
dimensions, above the 2000 that § 5 already allows. `Rabitq::new(metric, centroid, seed)` rebuilds
the quantizer from these fields exactly; nothing else about it is stored. The
rotation is regenerated from the seed, so a change to how
`quantize.rs` rotates or packs bits changes stored codes and needs a new format
version — its `code_format_is_stable` test exists to catch that.

Code that reads version 5 also reads version 4. Code that only knows version 4
refuses a version-5 index at the version check, before any other byte is read.
The error must say which way round it is: today's message assumes the index is
*older* and only says `REINDEX`. For an index written by a newer brindle it
should offer both fixes: upgrade the extension, or `REINDEX` — which an older
build carries out without quantization, since it ignores an option it does not
know.

**Element tuple.** Same header, neighbor pointers and attributes as version 4;
the vector is replaced by a pointer and the code:

```
offset size field
  0    16   header              as version 4; `dim` is still the vector's
 16  6·(level+1) neighbor_ptr[]  as version 4
  ·     ·   padding to an 8-byte boundary
  ·  16·attr_count attrs[]       as version 4
  ·     4   vector_block        ┐ the vector item for this element
  ·     2   vector_offset       ┘
  ·     2   reserved            zero; room for a per-element centroid id
  ·  code_len  code             `Quantizer::encode` output, little-endian
```

Attributes still come first, so a filtered search can reject a node from the
same small tuple it scores.

**Vector item**, on a new page kind (`kind = 4`, vector), item `kind = 3`:

```
offset size field
  0     1   kind                3 = vector
  1     1   flags               reserved, zero
  2     2   dim
  4     4   reserved            keeps the vector 8-byte aligned
  8   4·dim  vector              f32 components, as version 4 stored them
```

Vector pages are filled like the other two kinds
([§ 7.4](#74-allocation-and-free-space)), through `vector_insert_page`. Node
identity, neighbor chunks and their 6-byte entries are unchanged.

### 13.4 Fitting the quantizer

- **At build**, from every vector the build sees: the centroid is their mean,
  in the metric's space (unit vectors for cosine). Build already holds every
  vector in memory ([§ 7.1](#71-build)), so this is one extra pass.
- **A build on few rows, or none,** fits on what it has and raises a `NOTICE`
  suggesting a `REINDEX` once the table is loaded, as pgvector's IVFFlat does.
- **A build on an empty table** has nothing to fit. Its metapage holds
  `dim = 0`, `code_len = 0` and no centroid. The first insert with a vector
  writes `dim`, `code_len` and a zero centroid to the metapage, with `pd_lower`
  moved to cover it, in a WAL record of its own, **before** it writes anything
  else — its code is computed against that centroid, so the centroid must be
  durable first.

  RaBitQ is correct with any centroid, but a poor one costs recall, and no
  fixed choice is right for all data. Recall@10 at a beam factor of 3 (20,000
  rows, 128-d, as in § 13.5):

  | data | fitted centroid | zero centroid | first inserted vector |
  |---|---|---|---|
  | low-rank | 1.00 | 1.00 | 0.99 |
  | low-rank, offset from the origin | 1.00 | 0.76 | 0.99 |
  | isotropic | 0.79 | 0.79 | 0.57 |
  | 8 large clusters | 0.39 | 0.34 | 0.29 |

  The zero centroid is chosen because it loses on fewer kinds of data and less
  in total, its worst case is about the same, and it does not depend on which
  row happens to arrive first. The remedy for either is the
  `NOTICE`'s: `REINDEX` once the data is loaded.
- **An index with `dim = 0` has no quantizer.** An *ordered* scan of it returns
  no rows without building one. An unordered scan still returns every matching
  row — rows with attributes and no vector can exist before any vector does
  ([§ 11](#11-migration-from-the-interim-format)).
- **The quantizer never changes afterwards.** Moving the centroid would make
  every stored code wrong. Data that drifts far from what the index was built on
  costs recall until a `REINDEX` refits it.

### 13.5 Search

1. The scan reads the metapage, rebuilds the quantizer, and prepares the query
   once ([§ 6.2](#62-index-scan) step 1).
2. The layered search runs exactly as in version 4, but scores each node from
   its code. Predicates and tombstones work as before: they never depended on
   the vector. The core search is given the beam width from step 3 as its `ef`,
   so the filtered-search allowances — which are fixed multiples of `ef` — grow
   with it. A filtered version-5 scan may therefore do up to
   `brindle.beam_factor` times the work of a version-4 one, on much smaller
   tuples; that cost still does not grow with the size of the graph, which is
   the property those allowances protect.
3. The layer-0 beam is `ef_search × brindle.beam_factor` wide, capped at the
   same 10,000 that caps `ef_search` itself, so a session cannot make one scan's
   memory unbounded. `brindle.beam_factor` is a new session setting, an integer
   from 1 to 100. Every row in the beam is re-scored exactly from its vector
   item, then sorted.
4. The scan returns the nearest `ef_search` of those, in exact distance order,
   and ends — the same "at most `ef_search` rows" rule as version 4.

Step 3 is what keeps the ordering promise [§ 6.2](#62-index-scan) is built
around: rows reach the executor in exact distance order, and the distance
behind that order is never an estimate. The scan does not know the query's
`LIMIT`, so it cannot re-rank fewer rows than it might return. What is
approximate is only *which* rows make the beam, exactly as with version 4.

The default for `brindle.beam_factor` is measured, not set here, and the data
decides it. An in-memory simulation (20,000 rows, 128-d, `m = 16`,
`ef_search = 64`, codes scored through the real graph search, then the beam
re-ranked) gave recall@10, with tuples scored per query in brackets:

Tuples scored are graph-walk scores only; each search also re-ranks its whole
beam (`ef_search × factor` vector reads) on top.

| data | version 4 | factor 1 | factor 3 | factor 20 |
|---|---|---|---|---|
| low-rank | 1.00 (1280) | 0.98 (1313) | 1.00 (2859) | 1.00 (9078) |
| isotropic | 0.73 (1730) | 0.54 (1773) | 0.79 (3976) | 0.98 (11622) |
| 8 large clusters | 0.97 (1190) | 0.19 (1216) | 0.39 (1937) | 0.91 (2594) |

No single factor is right for all three. Data with a few large clusters is
RaBitQ's weak case — one centroid spends the code's bits on telling clusters
apart — and stays below version 4 even at factor 20. The setting's
documentation has to say so.

Unordered scans (a filter with no `ORDER BY`) read only attributes and TIDs, and
are unaffected.

### 13.6 Writes, vacuum and WAL

- **Build** ([§ 7.1](#71-build)): the layout pass also assigns each node a
  vector-item address, filling vector pages in id order; the write pass writes
  vector items and the code-carrying elements.
- **Insert** ([§ 7.2](#72-insert)): encode the vector first — a vector that
  cannot be encoded fails the insert before anything is written
  ([§ 13.7](#137-vectors-that-cannot-be-encoded)). Candidate search runs on
  codes, with the index's stored `ef_construction` as its width — never a
  session setting, so the graph does not depend on who inserted a row. The pool
  is then re-scored exactly before neighbor selection, so the graph is built
  from exact distances, as in version 4. Back-edge pruning
  reads candidate vectors from their vector items. Step 3 writes the vector item
  together with the empty chunks, before the element that points at it.
- **Vacuum**: unchanged. The tombstone is still one flag bit in the element. A
  vector item stays as long as its element does; reclaiming both is compaction's
  job ([§ 7.3](#73-delete-and-vacuum)).
- **WAL** ([§ 9.2](#92-what-each-record-covers)): a new node's record covers its
  chunks, its vector page and its element page — split by page, in that order,
  when that is more than 4 buffers. Writing the centroid after an empty-table
  build is one metapage record.

### 13.7 Vectors that cannot be encoded

The quantizer refuses two kinds of vector: one with a NaN or infinite component
(`QuantizeError::NonFinite`), and, under L2 and inner product, one whose norm is
above 1e16 (`QuantizeError::OutOfRange`), because its estimates would overflow
`f32`. A `real[]` column can hold either; `brindle_vector` already refuses
non-finite values.

- **A row** like that is refused with an error at build or insert, the same way
  an over-wide vector is ([§ 5](#5-sizing-and-limits)). One such row fails the
  whole build, under every metric, because the centroid is fitted over every row.
  Version 4 accepts these rows, so the error message has to name the row's
  problem and say that `quantization = 'none'` indexes it.
- **A query** like that is not an error. The graph walk scores with exact
  distances at `ef_search`, as version 4 does — no codes, no wider beam, and no
  sweep of the index.

### 13.8 The core-side interface

[§ 6.1](#61-the-core-side-accessor)'s `GraphStore::distance` stays the exact
distance: re-ranking and neighbor selection use it. Search gains a second way
to score — from a query prepared once — that a quantized store implements on
codes and the in-memory store implements as the exact distance, so every core
test and benchmark runs unchanged:

```rust
// shape, not signature: names and error plumbing are the implementation's
pub trait GraphStore {
    type Query;                                         // prepared once per search
    fn prepare(&self, query: &[f32]) -> Result<Self::Query, Self::Error>;
    fn score(&self, query: &Self::Query, node: NodeRef) -> Result<f32, Self::Error>;
    fn distance(&self, query: &[f32], node: NodeRef) -> Result<f32, Self::Error>;
    // … the rest of § 6.1 unchanged
}
```

`score` must not allocate, for the same reason `distance` must not.

### 13.9 Invariants

I1–I9 hold unchanged. I10 holds against an in-memory search that scores with
the same quantizer and re-ranks the same beam; it cannot hold against the exact
in-memory search, because estimates change which nodes a search visits.
In addition, in a version-5 index:

- **I11** Every element's `vector_block`/`vector_offset` names a vector item
  (`kind = 3`) on a vector page (`kind = 4`) whose `dim` equals the metapage's,
  and that item is durable before the element naming it.
- **I12** Every element's code is `code_len` bytes, and `code_len` is the length
  the metapage's quantizer implies for `dim`. `quant_kind`, `quant_bits`,
  `quant_seed` and a written centroid never change; only a `REINDEX` replaces
  them.
- **I13** A scan orders the rows it returns by exact distance. An estimate may
  decide which rows enter the beam, never the order they leave in.

### 13.10 Left to the implementation

- The exact trait signatures of [§ 13.8](#138-the-core-side-interface), and
  whether re-ranking lives in the core's search or in the scan.
- The default `brindle.beam_factor`, from measurements on more than one kind
  of data.
- The `NOTICE` threshold for a build on few rows.

---

## 14. Attributes in neighbor lists (format version 6)

An index with attribute columns stores each neighbor's attribute values in the
neighbor chunk, beside its address. Everything in §§ 3–12 still holds unless this
section says otherwise.

### 14.1 Why

A filtered search tests the predicate on every neighbor of a node it expands,
and on their neighbors when it bridges ([docs/FILTERING.md](FILTERING.md)). In
version 4 the values are in the neighbor's element tuple, so each node the search
meets for the first time costs an element page, whether or not it matches. When
matches are scattered, that is most of what a filtered search reads: nearly every
neighbor is new, and nearly every one is rejected.

The search has just read the list that named the neighbor. With the values in it,
testing a neighbor costs nothing more. An element page is still read for a node
the search scores, and for one it bridges over, to find that node's own list.

A copy cannot go stale. An element's attributes are written once: an `UPDATE`
makes a new heap tuple, and so a new element.

### 14.2 Layout

The metapage's `inline_attrs` holds the number of attribute columns, and each
chunk repeats it in `attr_count`. After the version-4 chunk's addresses:

```
offset size field
  0     8   header          as § 3.4, with attr_count = n
  8     6·capacity  entries[]    as § 3.4
  ·     ·   padding to an 8-byte boundary
  ·     8·n·capacity  payloads[]   entry 0's n values, then entry 1's, …
                                   (Int i64 / Float f64 bits / Null zero)
  ·     n·capacity    tags[]       one byte per value, in the same order;
                                   the element tuple's tag values
```

Payloads and tags are separate arrays so that payloads stay 8-byte aligned at 9
bytes a value instead of 16. Addresses come first and keep their offsets, so a
reader that does not filter never touches the rest.

Each attribute column adds 9 bytes to every slot: 288 bytes a row at `m = 16`,
against a 552-byte element tuple at 128 dimensions and a 3 112-byte one at 768.
Whole lists share a page, so the last few columns that still qualify cost more
than that: at 13 columns a page holds two lists, about 4 kB a row.

An unfiltered search on such an index reads the same number of pages but from a
larger set, so fewer of them are in the processor's cache: about a quarter slower
at 128 dimensions with two columns.

### 14.3 Choosing the version, and living with both

The build writes version 6 when the index has attribute columns, was not created
`WITH (inline_attributes = off)`, **and** two layer-0 chunks still fit one page
with their values. Otherwise it writes version 4. At the default degree that allows 13 columns, at `m = 64` two, and at the
largest degree (1024 slots) none. An index past the bar is slower to filter, not
refused. A list that spanned pages would cost every edge update its single-page,
single-record change ([§ 5](#5-sizing-and-limits)), and one just over half a page
would leave nearly half of every neighbor page empty.

The choice is made once, at build, from the catalog and not from the rows, so an
index built on an empty table gets the layout its first insert will need.
Changing the option later does nothing until a `REINDEX`, and the layout never
changes in between: scans, inserts and vacuum handle both, and an insert
into a version-4 index writes version-4 chunks. **An index built by 0.1.0 keeps
working after an upgrade**, and moves to version 6 at its next `REINDEX`.

0.1.0 itself cannot read version 6. It refuses one by its version number, with
the error that names `REINDEX`.

Writing an edge now needs the row of the node it names. An insert has already
read every node it links, or just written it, and keeps the row with the vector
([§ 7.2](#72-insert)). A node past that cache's limit is read again. Either way
every row is in hand before the chunk is locked, so the one-lock rule
([§ 8.1](#81-the-rule)) stands.

### 14.4 Invariants

- **I14** Every chunk's `attr_count` equals the metapage's `inline_attrs`, which
  is 0 exactly when the version is 4. Checked on read, not trusted.
- **I15** The values beside an address equal the attribute row of the element it
  names. A filtered search decides on them without looking at the element.

---

## References

- pgvector's HNSW storage — metapage, element tuples, separate neighbor tuples,
  page identification: <https://github.com/pgvector/pgvector>
- PostgreSQL: [Database Page Layout](https://www.postgresql.org/docs/current/storage-page-layout.html),
  [Generic WAL Records](https://www.postgresql.org/docs/current/generic-wal.html),
  [Index Access Method Interface](https://www.postgresql.org/docs/current/indexam.html)
- [ARCHITECTURE.md](ARCHITECTURE.md) § "On storage (the honest tradeoff)" — why
  the interim format existed at all
- [FILTERING.md](FILTERING.md) § "Tier 1 — indexed attributes" — what the
  attribute row in an element tuple is for
