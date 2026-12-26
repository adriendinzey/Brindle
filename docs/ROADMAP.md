# Brindle — Roadmap

Each phase is sized to be **independently demoable and resume-worthy**. The goal
is a polished P0–P4, not a half-built P0–P5. Ship depth, not breadth.

Legend: ✅ done · 🚧 in progress · ⬜ planned

---

## Phase 0 — Scaffold + exact distance ✅
*"A working PostgreSQL extension in Rust."*

- ✅ pgrx project scaffold, builds & loads as `CREATE EXTENSION brindle`
- ✅ Pure distance kernels (L2², cosine, inner product) with unit tests
- ✅ `#[pg_extern]` distance functions over `real[]`
- ✅ `criterion` micro-benchmark for distance kernels
- ✅ CI (GitHub Actions: fmt, clippy `-D warnings`, `cargo pgrx test` on pg16/pg17)

## Phase 1 — HNSW index access method ✅
*"Implemented a graph-based ANN index integrated with the planner."*

- ✅ In-memory HNSW: insert, layer assignment, greedy search, candidate heap
- ✅ `IndexAmRoutine`: `ambuild`, `aminsert`, `ambeginscan`, `amgettuple`, `amrescan`, `amendscan`
- ✅ `CREATE INDEX ... USING brindle (embedding) WITH (m, ef_construction, gamma)`
- ✅ GUC `brindle.ef_search`
- ✅ `brindle_vector` type + one operator class per metric (operators `<->`, `<=>`, `<#>`)
- ✅ Recall sanity vs brute force, calibrated against deliberately degraded builds
- ✅ Soft delete + `VACUUM` integration (`ambulkdelete`, `amvacuumcleanup`)
- ✅ Measured baseline against pgvector — [BENCHMARKS.md](BENCHMARKS.md)

## Phase 2 — Filter-aware search (the differentiator) ✅
*"Predicate-aware ANN: high recall under selective filters."* — see [FILTERING.md](FILTERING.md)

- ✅ γ-dense edge construction (`gamma` build param)
- ✅ Inline filterable attributes as **key columns after the vector**
  (equality, `IN` lists and ranges on numbers, dates and timestamps; equality and `IN`
  lists on text, `uuid` and enums; combined with `AND`). *Not `INCLUDE (...)`, which an earlier draft of this
  roadmap specified: a qual on an `INCLUDE` column never reaches the access
  method, so it would be post-filtering — see [FILTERING.md](FILTERING.md) § 3.*
- ✅ Predicate-aware expansion with ACORN-style bridging
- ✅ Reaching matching regions the query is not in — a filter correlated with
  vector position used to return nothing at all
- ✅ Selectivity sweep vs pgvector post-filter / iterative scan —
  [BENCHMARKS.md](BENCHMARKS.md), chart in the README

## Phase 3 — Durable storage ✅
*"Crash-safe index in Postgres buffer pages + WAL."* — see [STORAGE.md](STORAGE.md)

- ✅ Graph nodes and neighbor lists stored in Postgres buffer pages, laid out as
  [STORAGE.md](STORAGE.md) specifies. Scans read through the shared buffer
  cache; nothing is decoded into a per-backend copy, so there is no cold first
  query
- ✅ In-place `INSERT`: a new node touches only the pages it changes, and each
  page change is its own generic-WAL record, so a crash at any point leaves a
  valid index and replicas receive every write
- ✅ `ambulkdelete` / `amvacuumcleanup`: dead rows are tombstoned in place,
  WAL-logged, with the vacuum's buffer strategy and cost delay
- ⬜ Space reclaim: vacuum tombstones but never compacts, so an index under
  heavy churn grows until `REINDEX`. The page format already reserves the
  free-list fields compaction would use
- ⬜ Concurrent writers: inserts into one index are serialized behind a
  heavyweight lock today (reads are never blocked)

## Phase 4 — Hybrid search ✅
*"Unified lexical + semantic ranking with RRF."*

- ✅ Reciprocal Rank Fusion in the pure core, with tests
- ✅ `brindle_hybrid(relation, id_column, vector_column, text_column, query_text,
  query_vec, ...)` — a set-returning function fusing a Brindle vector search with
  a Postgres full-text search via RRF. The distance metric is read from the
  vector index's operator class (so the ORDER BY matches the index), the lexical
  side takes a `tsvector` or a raw text column, and results come back as
  `(id, score, vector_rank, text_rank)`.
- ✅ Worked filtered + hybrid RAG walkthrough in
  [`examples/rag/`](../examples/rag/README.md), runnable with no model or network
- ⬜ (stretch) better lexical scoring than `ts_rank`

## Phase 5 — Quantization + benchmarks 🚧
*"Memory-efficient and measured."*

- ✅ **RaBitQ** (1-bit) quantizer core with exact re-rank: sign bits 32× smaller
  than `f32` (28× at 768-d once each code's 12 bytes of correction factors are
  counted). Recall@10 at the default re-rank depth is ≥ 0.95 of an exact scan on
  low-rank data and on small clusters; a few large clusters need a much deeper
  re-rank, because codes are centred on a single global centroid
- ⬜ Codes stored in the index and used during graph traversal
- ⬜ Extended B-bit RaBitQ
- ✅ Recall@k against QPS on SIFT1M and a filtered sweep, both against pgvector, with
  charts in the README and one command each
- ⬜ The same curves for quantized indexes, once the index uses the codes
- ✅ Distance kernels the compiler can vectorize (portable, same result everywhere)
- ⬜ AVX2/AVX-512 kernels behind runtime dispatch

---

## Getting set up

The toolchain install, the WSL2 native-filesystem build loop, editing via VS Code
Remote-WSL, and parallel development with git worktrees are documented in one
place: **[DEVELOPMENT.md](DEVELOPMENT.md)**.

> **TL;DR:** on Windows, build inside WSL2 on the Linux-native filesystem
> (`~/code/brindle`), not under `/mnt/*` — `cargo` over the 9P mount is 5–10×
> slower. `cargo-pgrx` needs the Linux toolchain, so there is no native-Windows
> build path anyway.
