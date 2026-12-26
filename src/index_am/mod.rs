//! The brindle Index Access Method: `CREATE INDEX ... USING brindle`.
//!
//! Boundary layer only — it adapts the Postgres AM callback ABI to the pure
//! [`brindle_core::hnsw`] core. `ambuild` scans the heap into an in-memory graph
//! using the build parameters [`options`] parses from the index's `WITH (...)`
//! clause and lays it out onto index pages through [`paged`], `aminsert` adds a
//! node to those pages in place, and `ambulkdelete` tombstones what VACUUM
//! reclaims; [`scan`] answers `ORDER BY` distance queries by searching the pages
//! through the buffer cache. The on-disk format is `docs/STORAGE.md`. The metric a build
//! ranks by and the type its column holds both come from the index's operator
//! class — see [`opclass`].

pub mod attrs;
#[cfg(any(feature = "pg15", feature = "pg16"))]
mod list_clauses;
pub mod opclass;
pub mod options;
pub mod page;
pub mod paged;
pub mod scan;
mod workers;

use core::ffi::c_void;

use pgrx::itemptr::item_pointer_get_both;
use pgrx::prelude::*;
use pgrx::{pg_guard, pg_sys, Array, FromDatum, PgBox};

use brindle_core::filter::AttrValue;
use brindle_core::hnsw::build::GraphBuilder;
use brindle_core::hnsw::{insert_into, Hnsw, HnswParams};

use crate::pg_vector;
use opclass::VectorKind;
use options::build_params;
use page::{TidPair, UnrankableRow};
use paged::{PagedStore, StoreError};
use workers::Backend;

/// Handler returning the filled `IndexAmRoutine`; referenced by
/// `CREATE ACCESS METHOD brindle`.
#[pg_extern(sql = "
CREATE FUNCTION brindle_amhandler(internal) RETURNS index_am_handler
PARALLEL SAFE IMMUTABLE STRICT COST 0.0001
LANGUAGE c AS 'MODULE_PATHNAME', '@FUNCTION_NAME@';
CREATE ACCESS METHOD brindle TYPE INDEX HANDLER brindle_amhandler;
")]
fn brindle_amhandler(_fcinfo: pg_sys::FunctionCallInfo) -> PgBox<pg_sys::IndexAmRoutine> {
    // SAFETY: alloc_node pallocs a zeroed IndexAmRoutine with the right tag.
    let mut routine =
        unsafe { PgBox::<pg_sys::IndexAmRoutine>::alloc_node(pg_sys::NodeTag::T_IndexAmRoutine) };

    // Attribute operator classes use btree's 1..5 for their comparisons; the
    // vector classes' ordering operators live in the same numbering but are
    // distinguished by purpose, not by number.
    routine.amstrategies = attrs::MAX_STRATEGY;
    routine.amsupport = opclass::SUPPORT_PROCS; // distance, metric, indexed type
    routine.amoptsprocnum = 0;
    routine.amcanorder = false;
    routine.amcanorderbyop = true; // distance ORDER BY is the point of this AM
    routine.amcanbackward = false;
    routine.amcanunique = false;
    // Key column 1 is the vector; the columns after it are filterable
    // attributes, which have to be *key* columns for their quals to reach this
    // access method at all. See `attrs`.
    routine.amcanmulticol = true;
    routine.amoptionalkey = true; // ORDER BY-only scans carry no key clause
                                  // `IN` lists, tested as a whole during the one walk. Postgres 16 needs
                                  // `list_clauses` as well.
    routine.amsearcharray = true;
    routine.amsearchnulls = false;
    routine.amstorage = false;
    routine.amclusterable = false;
    routine.ampredlocks = false;
    routine.amcanparallel = false;
    routine.amcaninclude = false;
    routine.amusemaintenanceworkmem = false;
    routine.amparallelvacuumoptions = pg_sys::VACUUM_OPTION_NO_PARALLEL as u8;
    routine.amkeytype = pg_sys::InvalidOid;
    // Fields added by newer majors (amsummarizing, amcanbuildparallel, ...)
    // keep their zeroed defaults, which is the behavior we want everywhere.

    routine.ambuild = Some(ambuild);
    routine.ambuildempty = Some(ambuildempty);
    routine.aminsert = Some(aminsert);
    routine.ambulkdelete = Some(ambulkdelete);
    routine.amvacuumcleanup = Some(amvacuumcleanup);
    routine.amcostestimate = Some(amcostestimate);
    routine.amoptions = Some(options::amoptions);
    routine.amvalidate = Some(amvalidate);
    routine.ambeginscan = Some(scan::ambeginscan);
    routine.amrescan = Some(scan::amrescan);
    routine.amgettuple = Some(scan::amgettuple);
    routine.amendscan = Some(scan::amendscan);

    routine.into_pg_boxed()
}

// `real[]` is the on-ramp for data that already lives in arrays; brindle_vector
// is the compact form. Both index through the same access method. Strategy
// numbers are per metric — see [`opclass`].
extension_sql!(
    r#"
CREATE OPERATOR <-> (
    LEFTARG = real[], RIGHTARG = real[],
    FUNCTION = brindle_l2_distance,
    COMMUTATOR = '<->'
);

CREATE OPERATOR CLASS real_array_l2_ops
    DEFAULT FOR TYPE real[] USING brindle AS
    OPERATOR 1 <-> (real[], real[]) FOR ORDER BY float_ops,
    FUNCTION 1 brindle_l2_squared_distance(real[], real[]),
    FUNCTION 2 (real[], real[]) brindle_l2_metric(),
    FUNCTION 3 (real[], real[]) brindle_real_array_kind();
"#,
    name = "brindle_real_array_l2_ops",
    requires = [
        brindle_amhandler,
        brindle_l2_distance,
        brindle_l2_squared_distance,
        brindle_l2_metric,
        brindle_real_array_kind,
    ],
);

/// Accumulates the graph and the node-id → heap-TID table during a build.
/// Node ids are dense insertion order, so `heap_tids[i]` addresses node `i`.
struct BuildState {
    builder: GraphBuilder<Backend>,
    heap_tids: Vec<TidPair>,
    /// Rows with attributes but no vector to rank by: a NULL one, or one the
    /// metric gives no distance to anything ([`Metric::can_rank`]). They cannot go
    /// in the graph, and the index is not partial, so dropping them would make an
    /// unordered scan return fewer rows than a sequential scan of the same query.
    ///
    /// [`Metric::can_rank`]: brindle_core::vector::Metric::can_rank
    unrankable: Vec<UnrankableRow>,
    /// How many components each vector has; 0 until one has been seen.
    width: usize,
    kind: VectorKind,
}

/// Cost that takes an index path out of contention. Finite on purpose: the
/// planner derives an index path's run cost from `total - startup`, so two
/// infinities would leave it `NaN`, and a `NaN` cost compares equal to
/// everything — the path would then be dropped by luck of path ordering rather
/// than by being expensive. Matches Postgres' own `disable_cost`.
const DISABLED_COST: pg_sys::Cost = 1.0e10;

/// Copy one indexed datum into an owned `Vec<f32>`, whichever type the column
/// holds.
///
/// # Safety
/// `datum` must be a non-null value of `kind`'s type.
unsafe fn f32_vec_from_datum(kind: VectorKind, datum: pg_sys::Datum) -> Vec<f32> {
    match kind {
        VectorKind::RealArray => f32_vec_from_array_datum(datum),
        // Reading the components in place keeps this to the one copy the graph
        // needs, with no intermediate array.
        VectorKind::Vector => pg_vector::components_from_datum(datum),
    }
}

/// Copy one `real[]` datum into an owned `Vec<f32>`.
///
/// # Safety
/// `datum` must be a non-null, valid `real[]` value.
unsafe fn f32_vec_from_array_datum(datum: pg_sys::Datum) -> Vec<f32> {
    let array = Array::<f32>::from_polymorphic_datum(datum, false, pg_sys::FLOAT4ARRAYOID)
        .unwrap_or_else(|| error!("brindle: could not read real[] value"));
    // as_slice fails exactly when the array carries a null bitmap; this is the
    // per-tuple hot path of the build, so take the single-memcpy route and
    // keep the element-wise walk for the error message only.
    match array.as_slice() {
        Ok(values) => values.to_vec(),
        Err(_) => error!("brindle: vector must not contain NULL elements"),
    }
}

/// Per-tuple callback for `table_index_build_scan`.
#[pg_guard]
unsafe extern "C-unwind" fn build_callback(
    index: pg_sys::Relation,
    tid: pg_sys::ItemPointer,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    _tuple_is_alive: bool,
    state: *mut c_void,
) {
    // SAFETY: `state` is the BuildState that ambuild passed to
    // table_index_build_scan; Postgres hands it back unchanged, and the scan
    // does not outlive ambuild's stack frame.
    let state = &mut *state.cast::<BuildState>();
    if *isnull {
        // No vector to place in the graph or to rank — but the row still exists
        // and still has attributes, and this index claims to cover it. Keep it
        // beside the graph so an unordered scan can return it.
        let row = attrs::row_from_datums(index, values, isnull);
        state.unrankable.push((item_pointer_get_both(*tid), row));
        return;
    }
    // SAFETY: values[0]/isnull[0] is the vector — key column 1 — and we just
    // checked it is not null. Any further key columns are filterable
    // attributes, read below. `tid` points at the scanned tuple's live
    // ItemPointerData for the duration of this call.
    let vector = f32_vec_from_datum(state.kind, *values);
    let row = attrs::row_from_datums(index, values, isnull);
    // Refused here rather than after the graph is built: a vector wider than a
    // page holds can never be laid out, so building around it would only waste
    // the build.
    if let Err(e) = paged::check_indexable(vector.len(), row.len()) {
        error!("brindle: {e}");
    }
    if let Err(e) = paged::check_width(state.width, vector.len()) {
        error!("brindle: {e}");
    }
    state.width = vector.len();
    if !state.builder.graph().metric().can_rank(&vector) {
        state.unrankable.push((item_pointer_get_both(*tid), row));
        return;
    }
    match state.builder.add(vector, row) {
        Ok(_) => state.heap_tids.push(item_pointer_get_both(*tid)),
        Err(e) => error!("brindle: {e}"),
    }
}

#[pg_guard]
unsafe extern "C-unwind" fn ambuild(
    heap: pg_sys::Relation,
    index: pg_sys::Relation,
    index_info: *mut pg_sys::IndexInfo,
) -> *mut pg_sys::IndexBuildResult {
    attrs::check_columns(index);
    let mut state = BuildState {
        builder: GraphBuilder::new(build_params(index), 1 + workers::helpers(heap), Backend),
        heap_tids: Vec::new(),
        unrankable: Vec::new(),
        width: 0,
        kind: opclass::index_kind(index),
    };

    // SAFETY: heap/index/index_info are the live, locked relations Postgres
    // handed us; build_callback only touches `state`, which outlives the scan.
    let heap_tuples = pg_sys::table_index_build_scan(
        heap,
        index,
        index_info,
        true,
        true,
        Some(build_callback),
        (&mut state as *mut BuildState).cast(),
        core::ptr::null_mut(),
    );

    let graph = match state.builder.finish() {
        Ok(graph) => graph,
        Err(e) => error!("brindle: {e}"),
    };

    // Every row this index holds, not just the ones in the graph: this becomes
    // pg_class.reltuples for the index, and amvacuumcleanup reports the heap's
    // count for a non-partial index -- so counting only graph nodes would make
    // the number flip depending on which ran last.
    let index_tuples = (state.heap_tids.len() + state.unrankable.len()) as f64;
    // SAFETY: CREATE INDEX/REINDEX hands ambuild a freshly created, exclusively
    // locked relfilenode, so the main fork is empty as `build` requires.
    if let Err(e) = paged::build(
        index,
        pg_sys::ForkNumber::MAIN_FORKNUM,
        &graph,
        &state.heap_tids,
        &state.unrankable,
        state.width,
    ) {
        error!("brindle: {e}");
    }

    // SAFETY: alloc0 pallocs a zeroed IndexBuildResult in the caller's memory
    // context, which owns it from here on.
    let mut result = PgBox::<pg_sys::IndexBuildResult>::alloc0();
    result.heap_tuples = heap_tuples;
    result.index_tuples = index_tuples;
    result.into_pg()
}

#[pg_guard]
unsafe extern "C-unwind" fn ambuildempty(index: pg_sys::Relation) {
    // The init fork of an unlogged index: a metapage and no graph, so the index
    // is valid (and empty) after a crash resets the main fork from it.
    let hnsw = Hnsw::new(build_params(index));
    // SAFETY: Postgres calls ambuildempty right after creating the (empty)
    // init fork of the exclusively locked new index, as `build` requires.
    if let Err(e) = paged::build(index, pg_sys::ForkNumber::INIT_FORKNUM, &hnsw, &[], &[], 0) {
        error!("brindle: {e}");
    }
}

/// Add one row that has a vector: a node in the paged graph — the core's insert,
/// run over the pages, with the metapage written back last (docs/STORAGE.md §7.2)
/// — or, when the metric cannot rank the vector, an entry beside it.
///
/// # Safety
/// `index` is open and writable, and the caller holds the writer lock.
unsafe fn insert_node(
    index: pg_sys::Relation,
    vector: &[f32],
    row: &[AttrValue],
    heap_tid: TidPair,
) -> Result<(), StoreError> {
    let mut store = PagedStore::open_for_insert(index)?;
    if !store.can_rank(vector)? {
        return paged::insert_unrankable(index, heap_tid, row, vector.len());
    }
    insert_into(&mut store, vector, row, heap_tid)?;
    store.finish()?;
    Ok(())
}

/// Add one heap tuple to the index, returning whether it was indexed.
///
/// The node is written straight into the index pages — its neighbor chunks, its
/// element tuple, its own edges, then the back-edges that make it reachable and
/// finally the metapage — each change its own WAL record, in the order that
/// leaves a valid index after a crash at any point (docs/STORAGE.md §7.2, I5).
/// The cost is O(m · log n) page reads and a handful of page writes, not a
/// rewrite of the index.
///
/// Writers are serialized by a heavyweight lock held for the insert; scans take
/// no lock and may see the node before its back-edges are all in, which an
/// approximate index is entitled to (§8). An insert whose transaction aborts
/// leaves its node in place, exactly as any Postgres index does: the heap tuple
/// it names is invisible, and VACUUM tombstones it in due course.
// Signature fixed by the index AM ABI.
#[allow(clippy::too_many_arguments)]
#[pg_guard]
unsafe extern "C-unwind" fn aminsert(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
    heap_tid: pg_sys::ItemPointer,
    _heap: pg_sys::Relation,
    _check_unique: pg_sys::IndexUniqueCheck::Type,
    _index_unchanged: bool,
    _index_info: *mut pg_sys::IndexInfo,
) -> bool {
    // A NULL vector has nothing to place in the graph, but the row still exists
    // and this index is not partial, so it is kept beside the graph rather than
    // dropped — see `page::UnrankableRow`.
    //
    // SAFETY: values[0]/isnull[0] is the vector — key column 1 — and any further
    // key columns are filterable attributes. `index` is the open index relation
    // Postgres locked for this insert.
    let row = attrs::row_from_datums(index, values, isnull);
    let vector = if *isnull {
        None
    } else {
        // The column's type decides how the datum is read, exactly as it does
        // for a build — reading a vector as an array would reinterpret its
        // header.
        let v = f32_vec_from_datum(opclass::index_kind(index), *values);
        if let Err(e) = paged::check_indexable(v.len(), row.len()) {
            error!("brindle: {e}");
        }
        Some(v)
    };

    // SAFETY: `heap_tid` points at the ItemPointerData of the tuple being
    // inserted, valid for this call. The writer lock is released by transaction
    // abort if anything below raises.
    let tid = item_pointer_get_both(*heap_tid);
    pg_sys::LockPage(
        index,
        paged::WRITER_LOCK_BLOCK,
        pg_sys::ExclusiveLock as i32,
    );
    let result = match &vector {
        Some(v) => insert_node(index, v, &row, tid),
        None => paged::insert_unrankable(index, tid, &row, 0),
    };
    pg_sys::UnlockPage(
        index,
        paged::WRITER_LOCK_BLOCK,
        pg_sys::ExclusiveLock as i32,
    );
    if let Err(e) = result {
        error!("brindle: {e}");
    }
    true
}

/// Tombstone every node whose heap tuple VACUUM is about to remove.
///
/// This is not an optimization. VACUUM recycles a dead tuple's line pointer as
/// soon as every index has confirmed it dropped its references, so a node left
/// pointing at a recycled slot would later resolve to whatever new row landed
/// there — a wrong answer rather than a miss. Tombstoned nodes still route
/// traffic through the graph but are never returned, which is exactly the
/// guarantee needed here.
///
/// One sweep of the element pages, flipping one flag bit per dead row and
/// logging one WAL record per page that changed (docs/STORAGE.md §7.3).
///
/// TODO: reclaim the space too — tombstones keep their slot and their edges
/// forever, so a table churned enough grows the index without bound. The layout
/// supports compaction (free-list link, `free_head`); nothing produces it yet.
#[pg_guard]
unsafe extern "C-unwind" fn ambulkdelete(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
    callback: pg_sys::IndexBulkDeleteCallback,
    callback_state: *mut c_void,
) -> *mut pg_sys::IndexBulkDeleteResult {
    let Some(is_dead) = callback else {
        return stats;
    };
    // SAFETY: VACUUM passes a live IndexVacuumInfo naming the open index and
    // the buffer access strategy (possibly null) it wants reads to use.
    let (index, strategy) = ((*info).index, (*info).strategy);

    pg_sys::LockPage(
        index,
        paged::WRITER_LOCK_BLOCK,
        pg_sys::ExclusiveLock as i32,
    );
    let counts = paged::bulk_delete(index, strategy, |(block, offset)| {
        let mut tid = pg_sys::ItemPointerData::default();
        pg_sys::ItemPointerSet(&mut tid, block, offset);
        // SAFETY: VACUUM's own callback, given its own state and a tuple id
        // that lives for the call.
        is_dead(&mut tid, callback_state)
    });
    pg_sys::UnlockPage(
        index,
        paged::WRITER_LOCK_BLOCK,
        pg_sys::ExclusiveLock as i32,
    );
    let counts = match counts {
        Ok(c) => c,
        Err(e) => error!("brindle: {e}"),
    };

    // VACUUM either hands us the result of an earlier pass to accumulate into,
    // or NULL on the first pass, in which case allocating it is the AM's job.
    // SAFETY: a non-NULL `stats` is Postgres' own, palloc'd in the vacuum
    // context that outlives this call.
    let mut result = PgBox::from_pg(stats);
    if result.is_null() {
        result = PgBox::<pg_sys::IndexBulkDeleteResult>::alloc0().into_pg_boxed();
    }
    result.num_pages =
        pg_sys::RelationGetNumberOfBlocksInFork(index, pg_sys::ForkNumber::MAIN_FORKNUM);
    // Both counts span the whole index — graph nodes and rows with no vector —
    // for the reason in `ambuild`.
    result.num_index_tuples = counts.live as f64;
    result.tuples_removed += counts.removed as f64;
    result.into_pg()
}

#[pg_guard]
unsafe extern "C-unwind" fn amvacuumcleanup(
    info: *mut pg_sys::IndexVacuumInfo,
    stats: *mut pg_sys::IndexBulkDeleteResult,
) -> *mut pg_sys::IndexBulkDeleteResult {
    // Postgres refreshes the index's pg_class.relpages/reltuples from whatever
    // this returns, and skips the refresh on NULL — or on a result whose
    // `estimated_count` is set, which a vacuum that skipped all-visible pages
    // produces. Returning the input
    // unchanged therefore left those stale for the common case: a VACUUM that
    // finds no dead tuples never calls ambulkdelete, so nothing ever reported
    // how far the index had grown since it was built. The planner was costing
    // scans against the build-time size.
    //
    // SAFETY: `info` is Postgres' own vacuum state for this call. Postgres never
    // passes NULL here, and the code below relies on that too.
    if (*info).analyze_only {
        // An analyze-only pass must not touch the index; it is only here to let
        // an AM update its own statistics, and brindle keeps none of its own.
        return stats;
    }

    // SAFETY: a non-NULL `stats` is Postgres' own, palloc'd in the vacuum
    // context that outlives this call; otherwise allocating it is the AM's job.
    let mut result = PgBox::from_pg(stats);
    let fresh = result.is_null();
    if fresh {
        result = PgBox::<pg_sys::IndexBulkDeleteResult>::alloc0().into_pg_boxed();
    }

    // SAFETY: `info.index` is the open index relation Postgres locked for this
    // vacuum.
    let index = (*info).index;
    result.num_pages =
        pg_sys::RelationGetNumberOfBlocksInFork(index, pg_sys::ForkNumber::MAIN_FORKNUM);
    if fresh {
        // Only when ambulkdelete did not already count them.
        //
        // For a full index the vacuum's own heap count is the answer: every live
        // heap tuple has an entry, and tombstones are exactly the rows the heap
        // dropped. Asking the graph instead would turn a callback costing
        // microseconds into one that reads the whole index on every vacuum that
        // finds nothing to do.
        //
        // For a *partial* index it is not: `indpred` means most of those heap
        // tuples have no entry here, and reporting the heap's total would
        // overstate the index by however selective the predicate is — telling
        // the planner to avoid the very index made partial to be cheap. Rather
        // than guess, report nothing and leave its statistics where they were,
        // which is where they would have stayed before this callback reported
        // anything at all. Counting them properly means reading the index, and
        // that trade belongs with the storage work, not here.
        // Read the predicate from the catalog tuple, not `rd_indpred`: that
        // field is filled in lazily by RelationGetIndexPredicate and is null
        // here for a partial index nobody has planned against yet, which would
        // report the heap's count for exactly the indexes this guards.
        let partial = !pg_sys::heap_attisnull(
            (*index).rd_indextuple,
            pg_sys::Anum_pg_index_indpred as i32,
            core::ptr::null_mut(),
        );
        if partial {
            return stats;
        }
        result.num_index_tuples = (*info).num_heap_tuples;
        // Truthfully: a vacuum that skipped all-visible pages did not count
        // every tuple. Postgres skips the refresh entirely for an index whose
        // result says so, which means the numbers above land on a vacuum that
        // read the whole table and not otherwise — the honest cost of not
        // reading the index to find out.
        result.estimated_count = (*info).estimated_count;
    }
    result.into_pg()
}

// Signature fixed by the index AM ABI.
#[allow(clippy::too_many_arguments)]
#[pg_guard]
unsafe extern "C-unwind" fn amcostestimate(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    loop_count: f64,
    index_startup_cost: *mut pg_sys::Cost,
    index_total_cost: *mut pg_sys::Cost,
    index_selectivity: *mut pg_sys::Selectivity,
    index_correlation: *mut f64,
    index_pages: *mut f64,
) {
    // SAFETY: Postgres always passes valid, writable out-pointers to
    // amcostestimate, and `path` is the candidate IndexPath being costed.

    // Without an ORDER BY distance clause there is nothing to rank, so the scan
    // degrades to reading every node and testing the predicate — correct (see
    // `ScanSearch::start_unordered`) but linear, and a btree on the same column
    // beats it every time. Price it out so the planner reaches for it only when
    // nothing else can serve. A partial index gets here too, because a matching
    // predicate alone is enough for the planner to build a candidate path.
    //
    // This used to say the AM had no search operators at all. It has them now —
    // the attribute columns' comparisons — which is exactly why this path became
    // reachable and had to start working rather than erroring.
    if (*path).indexorderbys.is_null() {
        *index_startup_cost = DISABLED_COST;
        *index_total_cost = DISABLED_COST;
        *index_selectivity = 0.0;
        *index_correlation = 0.0;
        *index_pages = 0.0;
        return;
    }
    #[cfg(any(feature = "pg15", feature = "pg16"))]
    list_clauses::restore(root, path);

    // Cost the graph walk, not a full index read: descent visits about one
    // neighbor list per layer above 0, and the expected top layer for `n` nodes
    // under the level distribution (1/ln m) is log_m(n). Presetting this stops
    // genericcostestimate from assuming every index tuple is visited, which is
    // what lets a `LIMIT k` plan prefer this index over sorting the whole table.
    // TODO: fold in `brindle.ef_search` on both axes. It sizes the scan's work,
    // so a tuned-up session looks cheaper here than it is — and it is now also a
    // ceiling on the *rows* a scan yields, which this estimate does not model at
    // all: selectivity stays 1.0, so a scan returning `ef_search` rows is costed
    // as returning every matching one, and plans above it are sized off that
    // number.
    let m = HnswParams::default().m.max(2) as f64;
    let tuples = (*(*path).indexinfo).tuples.max(1.0);
    let entry_level = (tuples.ln() / m.ln()).floor().max(0.0);

    let mut costs = pg_sys::GenericCosts {
        numIndexTuples: (entry_level + 2.0) * m,
        // One walk however many values a list has. Left at 0, this would be read as
        // one descent for each.
        num_sa_scans: 1.0,
        ..Default::default()
    };
    #[cfg(any(feature = "pg15", feature = "pg16"))]
    list_clauses::cost(root, path, loop_count, &mut costs);
    #[cfg(not(any(feature = "pg15", feature = "pg16")))]
    pg_sys::genericcostestimate(root, path, loop_count, &mut costs);

    // The search runs to completion before the first tuple comes back, so the
    // startup cost is the whole index cost.
    *index_startup_cost = costs.indexTotalCost;
    *index_total_cost = costs.indexTotalCost;
    *index_selectivity = costs.indexSelectivity;
    *index_correlation = costs.indexCorrelation;
    *index_pages = costs.numIndexPages;
}

#[pg_guard]
unsafe extern "C-unwind" fn amvalidate(_opclass_oid: pg_sys::Oid) -> bool {
    // TODO: check the support functions an operator class must supply — proc 1's
    // signature, and that procs 2 and 3 return codes this build understands — so
    // a malformed class is rejected here rather than at the first build.
    true
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use core::ffi::c_void;
    use core::sync::atomic::Ordering;

    use pgrx::itemptr::item_pointer_get_both;
    use pgrx::prelude::*;
    use pgrx::{pg_guard, pg_sys, PgRelation};

    use brindle_core::hnsw::build::GraphBuilder;
    use brindle_core::hnsw::{Hnsw, HnswParams};
    use brindle_core::vector::Metric;

    use crate::index_am::page::{TidPair, UnrankableRow};
    use crate::index_am::paged::inspect::{self, Persisted, NODE_CACHE_LIMIT};

    /// The deterministic 4-dim vector the SQL fixtures build for row `i`.
    fn fixture_vector(i: i64) -> Vec<f32> {
        vec![
            (i % 17) as f32,
            ((i * 7) % 13) as f32,
            ((i * 3) % 11) as f32,
            (i % 5) as f32,
        ]
    }

    /// Insert rows `from..=to` of the fixture, each carrying
    /// [`fixture_vector`] of its own id.
    fn insert_fixture_rows(table: &str, from: i64, to: i64) {
        Spi::run(&format!(
            "INSERT INTO {table}
             SELECT i, ARRAY[(i % 17)::real, ((i * 7) % 13)::real,
                             ((i * 3) % 11)::real, (i % 5)::real]
             FROM generate_series({from}, {to}) i"
        ))
        .expect("insert");
    }

    fn create_fixture(table: &str, rows: i64) {
        Spi::run(&format!("CREATE TABLE {table} (id int, embedding real[])")).expect("create");
        insert_fixture_rows(table, 1, rows);
    }

    /// [`fixture_vector`] as a SQL literal.
    fn fixture_literal(row: i64) -> String {
        let elements: Vec<String> = fixture_vector(row).iter().map(|v| v.to_string()).collect();
        format!("ARRAY[{}]::real[]", elements.join(","))
    }

    fn plan_of(sql: &str) -> String {
        Spi::connect(|client| {
            client
                .select(&format!("EXPLAIN (COSTS OFF) {sql}"), None, &[])
                .expect("explain")
                .filter_map(|row| row.get::<String>(1).expect("plan line"))
                .collect::<Vec<String>>()
                .join("\n")
        })
    }

    /// The graph's own nearest neighbor for `query`, with a candidate budget
    /// wide enough that a miss means a broken graph rather than an unlucky walk.
    fn nearest(hnsw: &Persisted, query: &[f32]) -> (f32, usize) {
        hnsw.search(query, 1, 128)
            .expect("search")
            .first()
            .copied()
            .expect("a non-empty graph returns a neighbor")
    }

    /// The persisted graph of an index, the heap pointer of each node, and the
    /// rows it holds with no vector — read off its pages, and searched through
    /// the same paged path a scan uses.
    fn load_persisted(index: &str) -> (Persisted, Vec<TidPair>, Vec<UnrankableRow>) {
        inspect::read(index)
    }

    /// The `id` of the row a stored heap pointer addresses.
    fn heap_row_at(tid: &TidPair, table: &str) -> i64 {
        let (block, offset) = tid;
        Spi::get_one::<i64>(&format!(
            "SELECT id::bigint FROM {table} WHERE ctid = '({block},{offset})'::tid"
        ))
        .expect("spi")
        .expect("the stored heap pointer addresses a live row")
    }

    fn index_pages(index: &str) -> i64 {
        Spi::get_one::<i64>(&format!(
            "SELECT pg_relation_size('{index}') / current_setting('block_size')::bigint"
        ))
        .expect("spi")
        .expect("non-null")
    }

    #[pg_test]
    fn create_index_builds_and_persists() {
        create_fixture("t_build", 200);
        Spi::run("CREATE INDEX t_build_idx ON t_build USING brindle (embedding)")
            .expect("create index");
        let pages = index_pages("t_build_idx");
        assert!(pages >= 2, "expected metapage + data pages, got {pages}");
    }

    #[pg_test]
    fn create_index_on_empty_table() {
        Spi::run("CREATE TABLE t_empty (id int, embedding real[])").expect("create");
        Spi::run("CREATE INDEX t_empty_idx ON t_empty USING brindle (embedding)")
            .expect("create index");
        // The metapage alone: no element or neighbor page until a row arrives.
        assert_eq!(index_pages("t_empty_idx"), 1);
        let (hnsw, tids, unrankable) = load_persisted("t_empty_idx");
        assert_eq!(hnsw.len(), 0);
        assert_eq!(hnsw.dim(), 0, "no vector has fixed the dimension yet");
        assert!(tids.is_empty() && unrankable.is_empty());
    }

    #[pg_test]
    fn create_index_on_unlogged_table() {
        // Unlogged tables exercise ambuildempty (the init fork) too.
        Spi::run("CREATE UNLOGGED TABLE t_unlogged (id int, embedding real[])").expect("create");
        Spi::run("INSERT INTO t_unlogged SELECT i, ARRAY[i::real, (i + 1)::real] FROM generate_series(1, 50) i")
            .expect("insert");
        Spi::run("CREATE INDEX t_unlogged_idx ON t_unlogged USING brindle (embedding)")
            .expect("create index");
        assert!(index_pages("t_unlogged_idx") >= 2);
    }

    #[pg_test]
    fn built_graph_round_trips_through_pages() {
        create_fixture("t_rt", 100);
        // NULL vectors must stay out of the graph without breaking the build --
        // and must still reach the index, since it claims to cover them.
        Spi::run("INSERT INTO t_rt SELECT i, NULL FROM generate_series(101, 105) i")
            .expect("insert nulls");
        Spi::run("CREATE INDEX t_rt_idx ON t_rt USING brindle (embedding)").expect("create index");

        let (restored, tids, unrankable) = load_persisted("t_rt_idx");

        assert_eq!(
            unrankable.len(),
            5,
            "the NULL-vector rows are in the index, just not in the graph"
        );
        assert_eq!(
            restored.len(),
            100,
            "only the 100 non-NULL rows are in the graph"
        );
        assert_eq!(tids.len(), 100);
        assert!(tids.iter().all(|&(_, off)| off >= 1));

        // The persisted graph must behave exactly like an in-memory build over
        // the same vectors in heap order — the layout changes where bytes live,
        // never which node is nearest (docs/STORAGE.md I10).
        let mut local = Hnsw::new(HnswParams::default());
        for i in 1..=100 {
            local.insert(fixture_vector(i)).expect("insert");
        }
        for query in [
            vec![1.0_f32, 2.0, 3.0, 4.0],
            vec![16.0, 0.0, 10.0, 0.5],
            vec![8.0, 6.5, 5.0, 2.0],
        ] {
            assert_eq!(
                restored.search(&query, 10, 64).expect("search"),
                local.search(&query, 10, 64).expect("search"),
                "persisted graph diverged from in-memory build for {query:?}"
            );
        }
    }

    /// What a graph answers with a small budget, which is what tells two graphs over the
    /// same rows apart.
    fn answers<E: core::fmt::Debug>(
        search: impl Fn(&[f32]) -> Result<Vec<(f32, usize)>, E>,
    ) -> Vec<Vec<usize>> {
        (0..200)
            .map(|q| {
                let mut query = fixture_vector(q * 37);
                query[0] += 0.3;
                query[2] += 0.4;
                let found = search(&query).expect("search");
                found.into_iter().map(|(_, id)| id).collect()
            })
            .collect()
    }

    /// Past the first thousand rows a parallel build links rows in batches, and gets the
    /// same graph from any number of threads. Without parallelism it stays the graph that
    /// single inserts build.
    #[pg_test]
    fn a_parallel_build_gives_one_graph_for_any_number_of_workers() {
        create_fixture("t_par", 1200);
        // Rows that stay out of the graph, among those that go in it: the heap
        // pointers must still belong to the right nodes.
        Spi::run("INSERT INTO t_par SELECT -i, NULL FROM generate_series(1, 9) i").expect("nulls");
        insert_fixture_rows("t_par", 1201, 2000);

        let (mut single, mut batched) = (
            Hnsw::new(HnswParams::default()),
            GraphBuilder::new(HnswParams::default(), 2, ()),
        );
        for i in 1..=2000 {
            single.insert(fixture_vector(i)).expect("insert");
            batched.add(fixture_vector(i), vec![]).expect("add");
        }
        let batched = batched.finish().expect("finish");
        let single = answers(|q| single.search(q, 2, 2));
        let batched = answers(|q| batched.search(q, 2, 2));
        assert_ne!(single, batched, "the test cannot tell the two builds apart");

        for (workers, expected) in [(0, &single), (1, &batched), (4, &batched)] {
            Spi::run(&format!(
                "SET LOCAL max_parallel_maintenance_workers = {workers};
                 DROP INDEX IF EXISTS t_par_idx;
                 CREATE INDEX t_par_idx ON t_par USING brindle (embedding)"
            ))
            .expect("create index");
            let (graph, tids, unrankable) = load_persisted("t_par_idx");
            assert_eq!((graph.len(), tids.len(), unrankable.len()), (2000, 2000, 9));
            assert!(
                &answers(|q| graph.search(q, 2, 2)) == expected,
                "a build with {workers} workers gave another graph"
            );
            for node in [0, 999, 1000, 1199, 1200, 1511, 1512, 1999] {
                assert_eq!(heap_row_at(&tids[node], "t_par"), node as i64 + 1);
            }
        }
    }

    #[pg_test(error = "brindle: vector dimension mismatch: expected 4, got 2")]
    fn create_index_rejects_mixed_dimensions() {
        create_fixture("t_mixed", 10);
        Spi::run("INSERT INTO t_mixed VALUES (11, ARRAY[1,2]::real[])").expect("insert");
        Spi::run("CREATE INDEX ON t_mixed USING brindle (embedding)").expect("create index");
    }

    #[pg_test(error = "brindle: vector must not contain NULL elements")]
    fn create_index_rejects_null_elements() {
        Spi::run("CREATE TABLE t_nullelem (id int, embedding real[])").expect("create");
        Spi::run("INSERT INTO t_nullelem VALUES (1, ARRAY[1, NULL, 3]::real[])").expect("insert");
        Spi::run("CREATE INDEX ON t_nullelem USING brindle (embedding)").expect("create index");
    }

    #[pg_test]
    fn rows_inserted_into_a_vector_column_are_indexed() {
        // The insert path reads the datum the column's operator class describes,
        // so the vector type has to work here as well as `real[]` does.
        Spi::run("CREATE TABLE t_ins_vec (id int, embedding brindle_vector)").expect("create");
        Spi::run(
            "INSERT INTO t_ins_vec
             SELECT i, ARRAY[(i % 17)::real, ((i * 7) % 13)::real,
                             ((i * 3) % 11)::real, (i % 5)::real]::brindle_vector
             FROM generate_series(1, 50) i",
        )
        .expect("insert");
        Spi::run("CREATE INDEX t_ins_vec_idx ON t_ins_vec USING brindle (embedding)")
            .expect("create index");

        Spi::run("INSERT INTO t_ins_vec VALUES (51, '[3,9,6,1]'::brindle_vector)")
            .expect("insert after build");

        let (hnsw, tids, _) = load_persisted("t_ins_vec_idx");
        assert_eq!(hnsw.len(), 51, "the new row joined the graph");
        let (dist, id) = nearest(&hnsw, &[3.0, 9.0, 6.0, 1.0]);
        assert_eq!(dist, 0.0, "the inserted vector is its own nearest neighbor");
        assert_eq!(heap_row_at(&tids[id], "t_ins_vec"), 51);
    }

    #[pg_test]
    fn rows_inserted_after_build_are_indexed() {
        create_fixture("t_ins", 100);
        Spi::run("CREATE INDEX t_ins_idx ON t_ins USING brindle (embedding)")
            .expect("create index");
        insert_fixture_rows("t_ins", 101, 105);

        let (hnsw, tids, _) = load_persisted("t_ins_idx");
        assert_eq!(hnsw.len(), 105, "the five new rows joined the graph");
        assert_eq!(tids.len(), 105);

        for row in 101..=105 {
            let (dist, id) = nearest(&hnsw, &fixture_vector(row));
            assert_eq!(dist, 0.0, "row {row}'s own vector is its nearest neighbor");
            assert_eq!(
                heap_row_at(&tids[id], "t_ins"),
                row,
                "node {id} points at the wrong heap tuple"
            );
        }
    }

    #[pg_test]
    fn rows_inserted_after_build_come_back_from_an_index_scan() {
        // The end-to-end version of the check above: not just present in the
        // persisted graph, but actually returned by `ORDER BY <->`.
        create_fixture("t_ins_scan", 100);
        Spi::run("CREATE INDEX t_ins_scan_idx ON t_ins_scan USING brindle (embedding)")
            .expect("create index");
        insert_fixture_rows("t_ins_scan", 101, 105);
        Spi::run("SET LOCAL enable_seqscan = off").expect("set");

        for row in 101..=105 {
            let sql = format!(
                "SELECT id FROM t_ins_scan ORDER BY embedding <-> {} LIMIT 1",
                fixture_literal(row)
            );
            // Without this the assertion below would pass on a sequential scan
            // and prove nothing about the index.
            let plan = plan_of(&sql);
            assert!(
                plan.contains("Index Scan using t_ins_scan_idx"),
                "expected an index scan, got:\n{plan}"
            );
            assert_eq!(
                Spi::get_one::<i32>(&sql).expect("spi").expect("a row"),
                row as i32,
                "row {row} was inserted after the build but the index scan did not return it"
            );
        }
    }

    #[pg_test]
    fn insert_keeps_a_null_vector_out_of_the_graph_but_in_the_index() {
        create_fixture("t_ins_null", 20);
        Spi::run("CREATE INDEX t_ins_null_idx ON t_ins_null USING brindle (embedding)")
            .expect("create index");
        Spi::run("INSERT INTO t_ins_null VALUES (21, NULL)").expect("insert");

        let (hnsw, tids, unrankable) = load_persisted("t_ins_null_idx");
        assert_eq!(hnsw.len(), 20, "a NULL vector must not become a node");
        assert_eq!(tids.len(), 20);
        // Out of the graph is right; out of the index is the bug. This index has
        // no attribute columns, so the row is carried as a TID and an empty row.
        assert_eq!(
            unrankable.len(),
            1,
            "the NULL-vector row must still be in the index, beside the graph"
        );
        assert!(
            unrankable[0].1.is_empty(),
            "an index with no attribute columns stores no attribute values"
        );
    }

    /// A cosine index sets a zero vector aside whether it meets it in a build or
    /// an insert. Other metrics rank it like any other.
    #[pg_test]
    fn a_zero_vector_stays_out_of_a_cosine_graph_but_in_the_index() {
        Spi::run(
            "CREATE TABLE t_zero (id int, bucket int, embedding brindle_vector);
             INSERT INTO t_zero SELECT i, i % 3,
                 CASE WHEN i % 4 = 1 THEN '[0,0,-0]' ELSE format('[%s,1,2]', i) END::brindle_vector
             FROM generate_series(1, 400) i;
             CREATE INDEX t_zero_cos ON t_zero
                 USING brindle (embedding brindle_vector_cosine_ops, bucket);
             CREATE TABLE t_zero_other AS SELECT * FROM t_zero;
             CREATE INDEX t_zero_l2 ON t_zero_other USING brindle (embedding, bucket);
             INSERT INTO t_zero VALUES (401, 0, '[0,0,0]'), (402, 1, '[5,5,5]');
             INSERT INTO t_zero_other VALUES (401, 0, '[0,0,0]'), (402, 1, '[5,5,5]')",
        )
        .expect("setup");

        let (hnsw, tids, unrankable) = load_persisted("t_zero_cos");
        assert_eq!((hnsw.len(), tids.len(), unrankable.len()), (301, 301, 101));
        let (hnsw, _, unrankable) = load_persisted("t_zero_l2");
        assert_eq!((hnsw.len(), unrankable.len()), (402, 0));

        // Set aside, not lost: a scan by attribute alone returns every row.
        Spi::run("SET LOCAL enable_seqscan = off").expect("set");
        let sql = "SELECT count(*) FROM t_zero WHERE bucket = 0";
        let plan = plan_of(sql);
        assert!(plan.contains("t_zero_cos"), "expected the index:\n{plan}");
        // The 133 multiples of 3, and 401.
        assert_eq!(Spi::get_one::<i64>(sql).expect("spi"), Some(134));
    }

    /// The first vector fixes the width even when it cannot be ranked, so what a
    /// table may hold does not depend on which row comes first.
    #[pg_test(error = "brindle: vector dimension mismatch: expected 2, got 3")]
    fn a_zero_vector_fixes_the_width_of_a_build() {
        Spi::run(
            "CREATE TABLE t_zero_wf (embedding brindle_vector);
             INSERT INTO t_zero_wf VALUES ('[0,0]'), ('[1,2,3]');
             CREATE INDEX ON t_zero_wf USING brindle (embedding brindle_vector_cosine_ops)",
        )
        .expect("setup");
    }

    #[pg_test(error = "brindle: vector dimension mismatch: expected 2, got 3")]
    fn a_zero_vector_fixes_the_width_for_later_inserts() {
        Spi::run(
            "CREATE TABLE t_zero_wl (embedding brindle_vector);
             CREATE INDEX ON t_zero_wl USING brindle (embedding brindle_vector_cosine_ops);
             INSERT INTO t_zero_wl VALUES ('[0,0]');
             INSERT INTO t_zero_wl VALUES ('[1,2,3]')",
        )
        .expect("setup");
    }

    #[pg_test(error = "brindle: vector dimension mismatch: expected 2, got 3")]
    fn a_build_over_only_zero_vectors_records_their_width() {
        Spi::run(
            "CREATE TABLE t_zero_wb (embedding brindle_vector);
             INSERT INTO t_zero_wb VALUES ('[0,0]');
             CREATE INDEX ON t_zero_wb USING brindle (embedding brindle_vector_cosine_ops);
             INSERT INTO t_zero_wb VALUES ('[1,2,3]')",
        )
        .expect("setup");
    }

    #[pg_test(error = "brindle: vector dimension mismatch: expected 3, got 2")]
    fn a_zero_vector_of_the_wrong_width_is_refused_by_a_build() {
        Spi::run(
            "CREATE TABLE t_zero_w (embedding brindle_vector);
             INSERT INTO t_zero_w VALUES ('[1,2,3]'), ('[0,0]');
             CREATE INDEX ON t_zero_w USING brindle (embedding brindle_vector_cosine_ops)",
        )
        .expect("setup");
    }

    #[pg_test(error = "brindle: vector dimension mismatch: expected 3, got 2")]
    fn a_zero_vector_of_the_wrong_width_is_refused_by_an_insert() {
        Spi::run(
            "CREATE TABLE t_zero_wi (embedding brindle_vector);
             INSERT INTO t_zero_wi VALUES ('[1,2,3]');
             CREATE INDEX ON t_zero_wi USING brindle (embedding brindle_vector_cosine_ops);
             INSERT INTO t_zero_wi VALUES ('[0,0]')",
        )
        .expect("setup");
    }

    #[pg_test]
    fn insert_into_index_built_on_empty_table() {
        Spi::run("CREATE TABLE t_ins_empty (id int, embedding real[])").expect("create");
        Spi::run("CREATE INDEX t_ins_empty_idx ON t_ins_empty USING brindle (embedding)")
            .expect("create index");
        Spi::run("INSERT INTO t_ins_empty VALUES (1, ARRAY[1,2,3,4]::real[])").expect("insert");

        // An index built over no rows has no dimensionality yet; the first
        // insert is what fixes it.
        let (hnsw, tids, _) = load_persisted("t_ins_empty_idx");
        assert_eq!(hnsw.dim(), 4);
        assert_eq!(hnsw.len(), 1);
        assert_eq!(tids.len(), 1);
    }

    #[pg_test]
    fn inserts_extend_the_index_onto_new_pages() {
        // Wide vectors so the appended nodes are certain to outgrow the pages
        // the build allocated, exercising the extend path of the rewrite.
        Spi::run("CREATE TABLE t_ins_grow (id int, embedding real[])").expect("create");
        let load = |from: i64, to: i64| {
            Spi::run(&format!(
                "INSERT INTO t_ins_grow
                 SELECT i, ARRAY(SELECT ((i * d) % 97)::real
                                 FROM generate_series(1, 64) d)
                 FROM generate_series({from}, {to}) i"
            ))
            .expect("insert");
        };
        load(1, 30);
        Spi::run("CREATE INDEX t_ins_grow_idx ON t_ins_grow USING brindle (embedding)")
            .expect("create index");
        let pages_after_build = index_pages("t_ins_grow_idx");

        load(31, 90);
        assert!(
            index_pages("t_ins_grow_idx") > pages_after_build,
            "60 more 64-dim vectors must have needed more pages than {pages_after_build}"
        );

        let (hnsw, tids, _) = load_persisted("t_ins_grow_idx");
        assert_eq!(hnsw.len(), 90);
        assert_eq!(tids.len(), 90);
        // Every heap pointer still addresses the row whose vector its node holds
        // after the graph has been re-laid-out 60 times.
        for row in 1..=90 {
            let query: Vec<f32> = (1..=64).map(|d| ((row * d) % 97) as f32).collect();
            let (_, id) = nearest(&hnsw, &query);
            assert_eq!(heap_row_at(&tids[id], "t_ins_grow"), row);
        }
    }

    #[pg_test(error = "brindle: vector dimension mismatch: expected 4, got 2")]
    fn insert_rejects_mismatched_dimension() {
        create_fixture("t_ins_dim", 10);
        Spi::run("CREATE INDEX ON t_ins_dim USING brindle (embedding)").expect("create index");
        Spi::run("INSERT INTO t_ins_dim VALUES (11, ARRAY[1,2]::real[])").expect("insert");
    }

    /// Build an index over the shared fixture and read back the parameters the
    /// persisted graph was actually built with.
    fn build_with(table: &str, index: &str, with_clause: &str) -> Persisted {
        create_fixture(table, 60);
        Spi::run(&format!(
            "CREATE INDEX {index} ON {table} USING brindle (embedding) {with_clause}"
        ))
        .expect("create index");
        load_persisted(index).0
    }

    #[pg_test]
    fn reloptions_are_honored_at_build() {
        let small = build_with("t_opt_m8", "t_opt_m8_idx", "WITH (m = 8)");
        let large = build_with("t_opt_m32", "t_opt_m32_idx", "WITH (m = 32)");

        assert_eq!(small.m(), 8);
        assert_eq!(large.m(), 32);
        // A denser graph is a bigger graph: the degree caps scale with m, so
        // the stored neighbor lists must grow with it.
        assert!(
            large.edges() > small.edges(),
            "m = 32 should produce more links than m = 8"
        );
    }

    #[pg_test]
    fn reloptions_cover_every_build_parameter() {
        let hnsw = build_with(
            "t_opt_all",
            "t_opt_all_idx",
            "WITH (m = 6, ef_construction = 90, gamma = 2.5)",
        );
        assert_eq!(hnsw.m(), 6);
        assert_eq!(hnsw.ef_construction(), 90);
        assert!((hnsw.gamma() - 2.5).abs() < 1e-6, "got {}", hnsw.gamma());
    }

    #[pg_test]
    fn omitted_reloptions_fall_back_to_defaults() {
        let defaults = HnswParams::default();
        // ef_construction alone; m and gamma must keep their defaults.
        let hnsw = build_with(
            "t_opt_part",
            "t_opt_part_idx",
            "WITH (ef_construction = 128)",
        );
        assert_eq!(hnsw.ef_construction(), 128);
        assert_eq!(hnsw.m(), defaults.m);
        assert_eq!(hnsw.gamma(), defaults.gamma);

        let bare = build_with("t_opt_none", "t_opt_none_idx", "");
        assert_eq!(bare.m(), defaults.m);
        assert_eq!(bare.ef_construction(), defaults.ef_construction);
        assert_eq!(bare.gamma(), defaults.gamma);
    }

    #[pg_test(error = "unrecognized parameter \"nonesuch\"")]
    fn unknown_reloption_is_rejected() {
        create_fixture("t_opt_bad", 5);
        Spi::run("CREATE INDEX ON t_opt_bad USING brindle (embedding) WITH (nonesuch = 1)")
            .expect("create index");
    }

    #[pg_test]
    fn builds_over_out_of_line_vectors() {
        // Wide enough to be stored out of line, which is the path where reading
        // a vector has to detoast a copy and then release it.
        const DIMS: i64 = 2000;
        const ROWS: i64 = 20;
        Spi::run("CREATE TABLE t_toast_build (id int, embedding brindle_vector)").expect("create");
        Spi::run(&format!(
            "INSERT INTO t_toast_build
             SELECT i, ('[' || (SELECT string_agg(((j * i) % 97)::text, ',')
                                FROM generate_series(1, {DIMS}) j) || ']')::brindle_vector
             FROM generate_series(1, {ROWS}) i"
        ))
        .expect("insert");
        Spi::run("CREATE INDEX t_toast_build_idx ON t_toast_build USING brindle (embedding)")
            .expect("create index");

        let (graph, tids, _) = load_persisted("t_toast_build_idx");
        assert_eq!(graph.len() as i64, ROWS);
        assert_eq!(tids.len() as i64, ROWS);

        // Detoasting produced the stored components, not a copy of some other
        // row: searching for row 3's own vector finds row 3's node first.
        let row = 3;
        let query: Vec<f32> = (1..=DIMS).map(|j| ((j * row) % 97) as f32).collect();
        let nearest = graph.search(&query, 1, 64).expect("search");
        assert_eq!(
            nearest.first().map(|&(_, node)| node),
            Some(row as usize - 1)
        );
    }

    #[pg_test(error = "brindle: operator class does not match the type of the indexed column")]
    fn an_operator_class_that_misreports_its_type_is_rejected() {
        create_fixture("t_mismatch", 5);
        Spi::run(
            "CREATE OPERATOR CLASS mismatched_ops FOR TYPE real[] USING brindle AS
                 FUNCTION 1 brindle_l2_squared_distance(real[], real[]),
                 FUNCTION 2 (real[], real[]) brindle_l2_metric(),
                 FUNCTION 3 (real[], real[]) brindle_vector_kind()",
        )
        .expect("create operator class");
        Spi::run("CREATE INDEX ON t_mismatch USING brindle (embedding mismatched_ops)")
            .expect("create index");
    }

    const METRIC_FIXTURE_ROWS: i64 = 200;

    /// A vector whose direction and magnitude vary independently, so ranking by
    /// angle (cosine) and by distance (L2) disagree — which is what makes the
    /// metric an index was built with observable in its results.
    fn metric_fixture_vector(i: i64) -> Vec<f32> {
        let scale = (1 + i % 5) as f32;
        vec![
            (i % 13) as f32 * scale,
            (i % 7) as f32 * scale,
            scale,
            (i % 3) as f32 * scale,
        ]
    }

    /// Build an index over the metric fixture and return the graph Postgres
    /// persisted for it. `opclass` is empty to take the column's default.
    fn build_metric_fixture(table: &str, opclass: &str) -> Persisted {
        Spi::run(&format!(
            "CREATE TABLE {table} (id int, embedding brindle_vector)"
        ))
        .expect("create");
        Spi::run(&format!(
            "INSERT INTO {table}
             SELECT i, ARRAY[((i % 13) * (1 + i % 5))::real, ((i % 7) * (1 + i % 5))::real,
                             (1 + i % 5)::real, ((i % 3) * (1 + i % 5))::real]::brindle_vector
             FROM generate_series(1, {METRIC_FIXTURE_ROWS}) i"
        ))
        .expect("insert");
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING brindle (embedding {opclass})"
        ))
        .expect("create index");

        load_persisted(&format!("{table}_idx")).0
    }

    /// The same graph built in process, so any difference in results is the
    /// metric and not the build.
    fn in_memory_fixture(metric: Metric) -> Hnsw {
        let mut hnsw = Hnsw::new(HnswParams {
            metric,
            ..HnswParams::default()
        });
        for i in 1..=METRIC_FIXTURE_ROWS {
            hnsw.insert(metric_fixture_vector(i)).expect("insert");
        }
        hnsw
    }

    #[pg_test]
    fn each_opclass_builds_its_own_metric() {
        let query = vec![3.0_f32, 2.0, 1.0, 1.0];
        for (opclass, metric, other) in [
            ("brindle_vector_l2_ops", Metric::L2, Metric::Cosine),
            ("brindle_vector_cosine_ops", Metric::Cosine, Metric::L2),
            ("brindle_vector_ip_ops", Metric::InnerProduct, Metric::L2),
        ] {
            let indexed = build_metric_fixture(&format!("t_{opclass}"), opclass);
            assert_eq!(
                indexed.metric(),
                metric,
                "{opclass} recorded the wrong metric"
            );

            let expected = in_memory_fixture(metric)
                .search(&query, 10, 64)
                .expect("search");
            let under_other = in_memory_fixture(other)
                .search(&query, 10, 64)
                .expect("search");
            assert_ne!(
                expected, under_other,
                "fixture cannot tell {metric:?} from {other:?} apart"
            );
            assert_eq!(
                indexed.search(&query, 10, 64).expect("search"),
                expected,
                "{opclass} ranked by the wrong metric"
            );
        }
    }

    /// Stands in for VACUUM's "has this heap tuple gone away?" callback.
    ///
    /// # Safety
    /// `state` must point at the `Vec<TidPair>` of doomed tuples.
    #[pg_guard]
    unsafe extern "C-unwind" fn tid_is_doomed(
        tid: pg_sys::ItemPointer,
        state: *mut c_void,
    ) -> bool {
        let doomed = &*state.cast::<Vec<TidPair>>();
        doomed.contains(&item_pointer_get_both(*tid))
    }

    /// Run the index's bulk-delete pass over `doomed`, returning the number of
    /// tuples it reported removing. VACUUM itself cannot run inside the
    /// transaction wrapped around a test, so this drives the callback VACUUM
    /// would drive.
    ///
    /// That makes this a unit test of the callback, not of vacuuming: which rows
    /// Postgres decides are dead, whether it calls the AM at all, and what it
    /// does with the result are all outside it. `tests/sql/` covers the path
    /// end to end against a committed database — see `scripts/sql_test.sh`.
    fn bulk_delete(index: &str, mut doomed: Vec<TidPair>) -> f64 {
        // SAFETY: the index exists; PgRelation keeps it open across the call,
        // and `doomed` outlives the callback that reads it.
        unsafe {
            let relation = PgRelation::open_with_name(index).expect("open index");
            let mut info = pg_sys::IndexVacuumInfo {
                index: relation.as_ptr(),
                message_level: pg_sys::DEBUG2 as i32,
                ..Default::default()
            };
            let stats = pg_sys::index_bulk_delete(
                &mut info,
                core::ptr::null_mut(),
                Some(tid_is_doomed),
                (&mut doomed as *mut Vec<TidPair>).cast(),
            );
            (*stats).tuples_removed
        }
    }

    #[pg_test]
    fn the_default_opclass_is_l2() {
        assert_eq!(
            build_metric_fixture("t_default_vector", "").metric(),
            Metric::L2
        );

        create_fixture("t_default_array", 50);
        Spi::run("CREATE INDEX t_default_array_idx ON t_default_array USING brindle (embedding)")
            .expect("create index");
        assert_eq!(load_persisted("t_default_array_idx").0.metric(), Metric::L2);
    }

    #[pg_test]
    fn vacuumed_rows_stop_being_returned() {
        // A node left pointing at a vacuumed tuple is worse than a missing one:
        // VACUUM recycles that line pointer, so the node would later resolve to
        // whichever row lands in the slot.
        create_fixture("t_vac", 60);
        Spi::run("CREATE INDEX t_vac_idx ON t_vac USING brindle (embedding)")
            .expect("create index");

        let (_, tids, _) = load_persisted("t_vac_idx");
        let doomed: Vec<TidPair> = tids
            .iter()
            .copied()
            .filter(|tid| (1..=3).contains(&heap_row_at(tid, "t_vac")))
            .collect();
        assert_eq!(doomed.len(), 3);

        Spi::run("DELETE FROM t_vac WHERE id <= 3").expect("delete");
        assert_eq!(bulk_delete("t_vac_idx", doomed.clone()), 3.0);

        let (hnsw, tids, _) = load_persisted("t_vac_idx");
        assert_eq!(hnsw.len(), 60, "tombstones keep their slot in the graph");
        assert_eq!(hnsw.live_len(), 57);
        assert_eq!(hnsw.tombstones_seen_while_scoring(), 3);
        for row in 1..=3 {
            let hits = hnsw.search(&fixture_vector(row), 5, 128).expect("search");
            assert!(
                hits.iter().all(|&(_, id)| !doomed.contains(&tids[id])),
                "a vacuumed tuple was still reachable through the graph"
            );
        }

        // A row inserted afterwards is indexed as usual, alongside the tombstones.
        Spi::run("INSERT INTO t_vac VALUES (61, ARRAY[2,9,6,1]::real[])").expect("insert");
        let (hnsw, tids, _) = load_persisted("t_vac_idx");
        assert_eq!(hnsw.len(), 61);
        assert_eq!(hnsw.live_len(), 58);
        let (dist, id) = nearest(&hnsw, &[2.0, 9.0, 6.0, 1.0]);
        assert_eq!(dist, 0.0);
        assert_eq!(heap_row_at(&tids[id], "t_vac"), 61);
    }

    #[pg_test]
    fn bulk_delete_over_a_live_table_removes_nothing() {
        create_fixture("t_vac_live", 20);
        Spi::run("CREATE INDEX t_vac_live_idx ON t_vac_live USING brindle (embedding)")
            .expect("create index");

        assert_eq!(bulk_delete("t_vac_live_idx", Vec::new()), 0.0);
        let (hnsw, _, _) = load_persisted("t_vac_live_idx");
        assert_eq!(hnsw.live_len(), 20);
        assert_eq!(hnsw.deleted_count(), 0);
    }

    #[pg_test(error = "value 1 out of bounds for option \"m\"")]
    fn out_of_range_reloption_is_rejected() {
        create_fixture("t_opt_range", 5);
        Spi::run("CREATE INDEX ON t_opt_range USING brindle (embedding) WITH (m = 1)")
            .expect("create index");
    }

    #[pg_test(error = "invalid value for integer option \"m\": abc")]
    fn non_numeric_reloption_is_rejected() {
        create_fixture("t_opt_type", 5);
        Spi::run("CREATE INDEX ON t_opt_type USING brindle (embedding) WITH (m = 'abc')")
            .expect("create index");
    }

    /// `m` and `gamma` are each in range, but together they would size every
    /// node's link list — and the build's candidate pool — far past what a
    /// build can hold.
    #[pg_test(
        error = "brindle: m = 128 with gamma = 1024 would give each node up to 262144 neighbors"
    )]
    fn excessive_degree_combination_is_rejected() {
        create_fixture("t_opt_degree", 5);
        Spi::run(
            "CREATE INDEX ON t_opt_degree USING brindle (embedding) WITH (m = 128, gamma = 1024)",
        )
        .expect("create index");
    }

    #[pg_test]
    fn dense_but_bounded_combination_is_accepted() {
        // 2 * 16 * 32 = 1024, exactly the layer-0 degree ceiling: the largest
        // neighbor list that still fits one page (docs/STORAGE.md §5).
        let hnsw = build_with("t_opt_edge", "t_opt_edge_idx", "WITH (m = 16, gamma = 32)");
        assert_eq!(hnsw.m(), 16);
        assert!((hnsw.gamma() - 32.0).abs() < 1e-6, "got {}", hnsw.gamma());
    }

    #[pg_test(error = "brindle: m = 16 with gamma = 64 would give each node up to 2048 neighbors")]
    fn a_degree_that_would_not_fit_a_page_is_rejected() {
        create_fixture("t_opt_page", 5);
        Spi::run("CREATE INDEX ON t_opt_page USING brindle (embedding) WITH (m = 16, gamma = 64)")
            .expect("create index");
    }

    #[pg_test]
    fn a_neighbor_slot_naming_no_block_is_an_error_not_an_extension() {
        // `InvalidBlockNumber` means "extend the relation" to the buffer
        // manager. A damaged slot holding it must be refused, not followed — a
        // scan holds no writer lock, so following it would grow the index
        // unserialized, racing any insert that is extending it too.
        create_fixture("t_bad_slot", 60);
        Spi::run("CREATE INDEX t_bad_slot_idx ON t_bad_slot USING brindle (embedding)")
            .expect("create index");
        let (graph, _, _) = load_persisted("t_bad_slot_idx");
        let pages = index_pages("t_bad_slot_idx");
        graph.damage_entry_neighbor((u32::MAX, 1));
        let err = graph
            .search(&fixture_vector(1), 5, 64)
            .expect_err("a search through a slot naming no block");
        assert!(err.to_string().contains("invalid block"), "{err}");
        assert_eq!(
            index_pages("t_bad_slot_idx"),
            pages,
            "a reader extended the index"
        );
    }

    #[pg_test]
    fn a_line_pointer_running_past_its_page_is_an_error() {
        // The buffer manager checks a page's header on read, not its line
        // pointers. One stretched past the page must be refused rather than
        // handed out as a slice running into the next buffer.
        create_fixture("t_bad_lp", 60);
        Spi::run("CREATE INDEX t_bad_lp_idx ON t_bad_lp USING brindle (embedding)")
            .expect("create index");
        let (graph, _, _) = load_persisted("t_bad_lp_idx");
        graph.damage_entry_line_pointer(8000);
        let err = graph
            .search(&fixture_vector(1), 5, 64)
            .expect_err("a search reading a stretched item");
        assert!(err.to_string().contains("outside its page"), "{err}");
    }

    /// An 8-dimensional vector for row `i`, spread out enough that a small,
    /// sparse graph answers approximately — so two different graphs would
    /// answer differently.
    fn spread_vector(i: i64) -> Vec<f32> {
        (0..8)
            .map(|d| ((i * (2 * d + 3) + d * d * 7) % 101) as f32)
            .collect()
    }

    /// Insert rows `from..=to`, each carrying [`spread_vector`] of its id, in
    /// id order — one heap insert, and so one index insert, per row.
    fn insert_spread_rows(table: &str, from: i64, to: i64) {
        Spi::run(&format!(
            "INSERT INTO {table}
             SELECT i, ARRAY(SELECT ((i * (2 * d + 3) + d * d * 7) % 101)::real
                             FROM generate_series(0, 7) d ORDER BY d)
             FROM generate_series({from}, {to}) i"
        ))
        .expect("insert");
    }

    /// Row `i`'s vector in the attribute fixture: 8 dimensions, no two rows alike
    /// at the sizes used here.
    fn attr_vector(i: i64) -> Vec<f32> {
        (0..8i64)
            .map(|d| ((i * (2 * d + 3) + d * d * 7) % 10_007) as f32)
            .collect()
    }

    /// `rows` rows of [`attr_vector`] with two attributes, indexed together: an
    /// integer that is sometimes NULL and a float that is sometimes NaN.
    fn create_attr_fixture(table: &str, rows: i64, with: &str) {
        Spi::run(&format!(
            "CREATE TABLE {table} (id int, embedding real[], bucket int, price float8)"
        ))
        .expect("create");
        insert_attr_rows(table, 1, rows);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING brindle (embedding, bucket, price) {with}"
        ))
        .expect("create index");
    }

    fn insert_attr_rows(table: &str, from: i64, to: i64) {
        Spi::run(&format!(
            "INSERT INTO {table}
             SELECT i, ARRAY(SELECT ((i * (2 * d + 3) + d * d * 7) % 10007)::real
                             FROM generate_series(0, 7) d ORDER BY d),
                    CASE WHEN i % 17 = 0 THEN NULL ELSE i % 20 END,
                    CASE WHEN i % 23 = 0 THEN 'NaN' ELSE i / 8.0 END
             FROM generate_series({from}, {to}) i"
        ))
        .expect("insert");
    }

    /// The ids a few filtered top-10 queries return, in order, ranked by
    /// `distance(query)`.
    fn filtered_top_10(table: &str, distance: impl Fn(&str) -> String) -> Vec<Vec<i32>> {
        let mut answers = Vec::new();
        for filter in ["bucket = 3", "bucket < 2 AND price > 20", "price <= 30"] {
            for q in 0..5 {
                let query: Vec<String> = attr_vector(150 * q + 40)
                    .iter()
                    .map(f32::to_string)
                    .collect();
                let query = format!("ARRAY[{}]::real[]", query.join(","));
                let sql = format!(
                    "SELECT id FROM {table} WHERE {filter} ORDER BY {} LIMIT 10",
                    distance(&query)
                );
                answers.push(
                    Spi::get_one::<Vec<i32>>(&format!("SELECT array_agg(id) FROM ({sql}) s"))
                        .expect("spi")
                        .expect("rows"),
                );
            }
        }
        answers
    }

    /// [`filtered_top_10`] through the index, with the filter pushed into it.
    fn filtered_answers(table: &str) -> Vec<Vec<i32>> {
        Spi::run("SET LOCAL enable_seqscan = off").expect("set");
        let ranked = |query: &str| format!("embedding <-> {query}");
        let plan = plan_of(&format!(
            "SELECT id FROM {table} WHERE bucket = 3 ORDER BY {} LIMIT 10",
            ranked("ARRAY[1,2,3,4,5,6,7,8]::real[]")
        ));
        assert!(
            plan.contains("Index Cond"),
            "filter not pushed down:\n{plan}"
        );
        filtered_top_10(table, ranked)
    }

    /// The exact answers: a function call is not something the index can order by.
    fn exact_answers(table: &str) -> Vec<Vec<i32>> {
        filtered_top_10(table, |query| {
            format!("brindle_l2_distance(embedding, {query})")
        })
    }

    #[pg_test]
    fn neighbor_lists_carry_their_neighbors_attributes() {
        create_attr_fixture("t_inline", 300, "");
        let (built, _, _) = load_persisted("t_inline_idx");
        assert_eq!(built.version(), 6);
        assert_eq!(built.check_inline_attrs(), built.edges());

        // Inserts write rows beside new edges and rewrite pruned lists.
        insert_attr_rows("t_inline", 301, 600);
        let (grown, _, _) = load_persisted("t_inline_idx");
        assert_eq!(grown.len(), 600);
        assert_eq!(grown.check_inline_attrs(), grown.edges());

        // An index built empty has to choose the layout before it has a row.
        create_attr_fixture("t_inline_empty", 0, "");
        insert_attr_rows("t_inline_empty", 1, 50);
        let (empty, _, _) = load_persisted("t_inline_empty_idx");
        assert_eq!(empty.version(), 6);
        assert_eq!(empty.check_inline_attrs(), empty.edges());
        assert!(empty.edges() > 0);

        // The init fork an unlogged index is reset from after a crash has to
        // name the same layout, or inserts after the reset would not match it.
        Spi::run("CREATE UNLOGGED TABLE t_inline_unlogged (id int, embedding real[], bucket int)")
            .expect("create");
        Spi::run(
            "CREATE INDEX t_inline_unlogged_idx ON t_inline_unlogged
             USING brindle (embedding, bucket)",
        )
        .expect("create index");
        assert_eq!(init_fork_version("t_inline_unlogged_idx"), 6);
    }

    /// The format version in an unlogged index's init fork.
    fn init_fork_version(index: &str) -> u32 {
        // SAFETY: the relation is open for as long as it is read, and its init
        // fork has a metapage, whose version sits right after the magic
        // (docs/STORAGE.md § 3.2).
        unsafe {
            let relation = PgRelation::open_with_name(index).expect("open index");
            let buf = pg_sys::ReadBufferExtended(
                relation.as_ptr(),
                pg_sys::ForkNumber::INIT_FORKNUM,
                0,
                pg_sys::ReadBufferMode::RBM_NORMAL,
                core::ptr::null_mut(),
            );
            let contents = pg_sys::PageGetContents(pg_sys::BufferGetPage(buf)).cast::<u8>();
            let version = contents.add(4).cast::<u32>().read_unaligned();
            pg_sys::ReleaseBuffer(buf);
            u32::from_le(version)
        }
    }

    #[pg_test]
    fn an_index_from_0_1_0_still_answers_and_grows() {
        // Turning the values off gives the layout 0.1.0 wrote, byte for byte. The
        // graph is the same either way, so every answer must be too, before and
        // after inserts.
        create_attr_fixture("t_v6", 400, "");
        create_attr_fixture("t_v4", 400, "WITH (inline_attributes = off)");

        assert_eq!(load_persisted("t_v4_idx").0.version(), 4);
        assert_eq!(filtered_answers("t_v4"), filtered_answers("t_v6"));

        insert_attr_rows("t_v4", 401, 700);
        insert_attr_rows("t_v6", 401, 700);
        let (old, new) = (load_persisted("t_v4_idx").0, load_persisted("t_v6_idx").0);
        assert_eq!(
            (old.version(), old.len()),
            (4, 700),
            "an insert keeps the layout"
        );
        assert_eq!((new.version(), new.len()), (6, 700));
        assert_eq!(old.edges(), new.edges());
        assert_eq!(filtered_answers("t_v4"), filtered_answers("t_v6"));

        // Only a rebuild moves an index between layouts. It needs the index
        // closed.
        drop((old, new));
        Spi::run("ALTER INDEX t_v4_idx RESET (inline_attributes)").expect("alter");
        assert_eq!(load_persisted("t_v4_idx").0.version(), 4);
        Spi::run("REINDEX INDEX t_v4_idx").expect("reindex");
        assert_eq!(load_persisted("t_v4_idx").0.version(), 6);
    }

    #[pg_test]
    fn lists_too_long_for_attributes_are_kept_without_them() {
        // Two lists of 512 neighbors with two values each do not fit a page; the
        // addresses alone do, and the index must still build, grow and filter.
        create_attr_fixture("t_dense", 200, "WITH (m = 64, gamma = 4)");
        let (dense, _, _) = load_persisted("t_dense_idx");
        assert_eq!(dense.version(), 4);
        insert_attr_rows("t_dense", 201, 220);
        // Sorted: rows equally near the query may come in either order.
        let sorted = |mut answers: Vec<Vec<i32>>| {
            answers.iter_mut().for_each(|ids| ids.sort_unstable());
            answers
        };
        assert_eq!(
            sorted(filtered_answers("t_dense")),
            sorted(exact_answers("t_dense"))
        );
        // Nor does an index with no attribute columns have any to keep.
        create_fixture("t_plain", 20);
        Spi::run("CREATE INDEX t_plain_idx ON t_plain USING brindle (embedding)")
            .expect("create index");
        assert_eq!(load_persisted("t_plain_idx").0.version(), 4);
    }

    #[pg_test]
    fn a_filtered_scan_reads_no_element_to_reject_it() {
        // Most neighbors are rejected. With the values beside the addresses that
        // costs nothing; without them it costs an element page for each node met.
        // The rest is the lists themselves, which at this size is most of it.
        create_attr_fixture("t_reads_v6", 1500, "");
        create_attr_fixture("t_reads_v4", 1500, "WITH (inline_attributes = off)");
        let touched = |table: &str| {
            let answers = filtered_answers(table);
            let before = buffers_touched();
            assert_eq!(filtered_answers(table), answers);
            buffers_touched() - before
        };
        let (with, without) = (touched("t_reads_v6"), touched("t_reads_v4"));
        assert!(
            4 * with < 3 * without,
            "{with} buffers with values in the lists, {without} without"
        );
    }

    #[pg_test]
    fn an_insert_does_not_go_back_for_neighbors_attributes() {
        // Linking a row writes its attributes and its neighbors' beside the new
        // edges. The insert has read all of them already, so that costs nothing
        // next to an index that keeps no attributes in its lists. Twice over:
        // where every list has room and only gains an entry, and where every
        // list is full and is pruned.
        for rows in [25, 400] {
            let touched = |layout: &str| {
                let table = format!("t_ins_{layout}_{rows}");
                create_attr_fixture(
                    &table,
                    rows,
                    &format!("WITH (inline_attributes = {layout})"),
                );
                insert_attr_rows(&table, rows + 1, rows + 1);
                let before = buffers_touched();
                insert_attr_rows(&table, rows + 2, rows + 2);
                buffers_touched() - before
            };
            let (with, without) = (touched("on"), touched("off"));
            assert!(
                with <= without + 5,
                "{rows} rows: {with} buffers with attributes in the lists, {without} without"
            );
        }
    }

    /// Shared buffers this backend has touched so far.
    fn buffers_touched() -> i64 {
        // SAFETY: a counter this backend alone updates.
        unsafe { pg_sys::pgBufferUsage.shared_blks_hit + pg_sys::pgBufferUsage.shared_blks_read }
    }

    #[pg_test]
    fn an_insert_reads_each_node_about_once() {
        // Choosing neighbors compares the same few vectors with each other many
        // times. An insert that went back to the page for each comparison would
        // touch tens of buffers per node in the index; reading each vector once
        // leaves about one, plus a couple for each neighbor list on the way.
        let rows = 400;
        Spi::run("CREATE TABLE t_ins_reads (id int, embedding real[])").expect("create");
        insert_spread_rows("t_ins_reads", 1, rows);
        Spi::run("CREATE INDEX t_ins_reads_idx ON t_ins_reads USING brindle (embedding)")
            .expect("create index");
        // The first insert also pays for catalog lookups; measure the second.
        insert_spread_rows("t_ins_reads", rows + 1, rows + 1);

        let before = buffers_touched();
        insert_spread_rows("t_ins_reads", rows + 2, rows + 2);
        let touched = buffers_touched() - before;
        // At most every element once, and two buffers for each of a few dozen
        // lists read or written: 520 as this was written. Reading just the
        // tombstones a second time makes it 642.
        assert!(
            touched <= 580,
            "one insert into {rows} rows touched {touched} buffers"
        );
    }

    #[pg_test]
    fn inserting_rows_builds_the_graph_a_build_would() {
        // Insert runs the same algorithm as the build, over pages instead of
        // memory, drawing levels from the PRNG state the build persisted. So
        // 100 rows built and 300 inserted must give the graph 400 rows built
        // at once give — the same answers, not just answers as good (I10).
        let with = "WITH (m = 4, ef_construction = 16)";
        for table in ["t_par_built", "t_par_grown"] {
            Spi::run(&format!("CREATE TABLE {table} (id int, embedding real[])")).expect("create");
        }
        insert_spread_rows("t_par_built", 1, 400);
        Spi::run(&format!(
            "CREATE INDEX t_par_built_idx ON t_par_built USING brindle (embedding) {with}"
        ))
        .expect("create index");
        insert_spread_rows("t_par_grown", 1, 100);
        Spi::run(&format!(
            "CREATE INDEX t_par_grown_idx ON t_par_grown USING brindle (embedding) {with}"
        ))
        .expect("create index");
        insert_spread_rows("t_par_grown", 101, 250);
        // The rest with room for only ten vectors, so most reads miss: what an
        // insert keeps must never decide what it links.
        NODE_CACHE_LIMIT.store(80, Ordering::Relaxed);
        insert_spread_rows("t_par_grown", 251, 400);

        let (built, _, _) = load_persisted("t_par_built_idx");
        let (grown, _, _) = load_persisted("t_par_grown_idx");
        assert_eq!(built.len(), 400);
        assert_eq!(grown.len(), 400);
        assert_eq!(
            built.edges(),
            grown.edges(),
            "the two graphs hold different edges"
        );

        let vectors: Vec<Vec<f32>> = (1..=400).map(spread_vector).collect();
        let mut approximate = 0;
        for q in 0..200 {
            let query = spread_vector(1000 + q);
            let a = built.search(&query, 5, 5).expect("search");
            let b = grown.search(&query, 5, 5).expect("search");
            // Positions are insertion order in both: build lays rows out in id
            // order, and inserts append.
            assert_eq!(a, b, "query {q}: built and grown indexes disagree");

            let mut exact: Vec<f32> = vectors
                .iter()
                .map(|v| built.metric().distance(&query, v).expect("distance"))
                .collect();
            exact.sort_by(f32::total_cmp);
            exact.truncate(5);
            let found: Vec<f32> = a.iter().map(|&(d, _)| d).collect();
            if found != exact {
                approximate += 1;
            }
        }
        // If every search were exact, any two graphs over these rows would
        // agree and the comparison above would prove nothing.
        assert!(
            approximate > 0,
            "every search was exact, so this cannot tell two graphs apart"
        );
    }
}
