//! Session-level configuration (GUCs) for brindle.
//!
//! Boundary layer: these are the runtime knobs a user reaches through `SET` /
//! `postgresql.conf`. Build-time knobs are per-index instead and live in
//! [`crate::index_am::options`].

use std::cell::Cell;
use std::ffi::{c_void, CString};

use pgrx::guc::{GucContext, GucFlags, GucRegistry, GucSetting};
use pgrx::{pg_guard, pg_sys};

/// Backing storage for `brindle.ef_search`. The boot value matches
/// [`brindle_core::hnsw::HnswParams::default`]'s `ef_construction`, so an
/// untuned session searches with the same budget the graph was built at.
static EF_SEARCH: GucSetting<i32> = GucSetting::<i32>::new(DEFAULT_EF_SEARCH);

const DEFAULT_EF_SEARCH: i32 = 64;

/// 1 is simply the smallest pool that means anything. Note it is a floor on the
/// setting, not on a scan's output: a scan searches at exactly this pool and
/// returns what it finds, so setting it to 1 gets you one row.
const MIN_EF_SEARCH: i32 = 1;

/// `ef_search` sizes a scan's candidate heap and visited set, so it is the one
/// knob a user can point at memory. The cap keeps a single scan's transient
/// allocation bounded while still allowing a near-exhaustive walk of a large
/// index.
const MAX_EF_SEARCH: i32 = 10_000;

/// Register brindle's GUCs. Call once from `_PG_init`.
pub fn init() {
    // SAFETY: the one hook is a `GucIntAssignHook`.
    unsafe {
        GucRegistry::define_int_guc_with_hooks(
            c"brindle.ef_search",
            c"Candidate pool size for brindle index scans.",
            c"Larger values raise recall and cost. This is also the ceiling on how \
             many rows a scan can return, so a query with a larger LIMIT, or none, \
             reads the whole table instead of the index. Raise this to at least the \
             LIMIT. Applies per query, and needs no rebuild.",
            &EF_SEARCH,
            MIN_EF_SEARCH,
            MAX_EF_SEARCH,
            GucContext::Userset,
            GucFlags::default(),
            None,
            Some(replan_on_change),
            None,
        );
    }
}

/// Drop the session's cached plans when `brindle.ef_search` changes. Whether an index
/// scan can return enough rows is settled in planning, so a plan kept from a higher
/// value would cut an answer short, and one from a lower value would go on reading the
/// whole table. Postgres does the same for `session_replication_role`.
#[pg_guard]
unsafe extern "C-unwind" fn replan_on_change(value: i32, _extra: *mut c_void) {
    if value != EF_SEARCH.get() && !KEEP_PLANS.get() {
        pg_sys::ResetPlanCache();
    }
}

/// The current session's search budget, for use by an index scan.
pub fn ef_search() -> usize {
    // Postgres clamps assignments to the registered range, so this only guards
    // against a read before `init()` ran.
    EF_SEARCH.get().max(MIN_EF_SEARCH) as usize
}

thread_local! {
    /// Set while [`with_ef_search_for`] changes the setting.
    static KEEP_PLANS: Cell<bool> = const { Cell::new(false) };
}

/// Run `query` with `brindle.ef_search` raised to at least `rows`, so that an index
/// scan inside it can return that many. The session's value is back afterwards.
///
/// If `query` raises a Postgres error, ending the transaction restores the value.
///
/// The session's cached plans are left alone, so `query` must be planned afresh.
pub fn with_ef_search_for<T>(rows: i32, query: impl FnOnce() -> T) -> T {
    let wanted = rows.min(MAX_EF_SEARCH);
    if EF_SEARCH.get() >= wanted {
        return query();
    }
    let value = CString::new(wanted.to_string()).unwrap_or_default();
    // SAFETY: both strings outlive the call, which copies them. The nesting level is
    // closed below, as the function's own `SET` clause would do it.
    KEEP_PLANS.set(true);
    let level = unsafe {
        let level = pg_sys::NewGUCNestLevel();
        pg_sys::set_config_option(
            c"brindle.ef_search".as_ptr(),
            value.as_ptr(),
            pg_sys::GucContext::PGC_USERSET,
            pg_sys::GucSource::PGC_S_SESSION,
            pg_sys::GucAction::GUC_ACTION_SAVE,
            true,
            0,
            false,
        );
        level
    };
    KEEP_PLANS.set(false);
    let result = query();
    KEEP_PLANS.set(true);
    // SAFETY: `level` is the innermost level still open.
    unsafe { pg_sys::AtEOXact_GUC(true, level) };
    KEEP_PLANS.set(false);
    result
}

#[cfg(any(test, feature = "pg_test"))]
#[pgrx::pg_schema]
mod tests {
    use pgrx::prelude::*;

    use crate::guc;

    #[pg_test]
    fn ef_search_defaults_to_boot_value() {
        let shown = Spi::get_one::<String>("SHOW brindle.ef_search")
            .expect("SPI failed")
            .expect("null result");
        assert_eq!(shown, "64");
        assert_eq!(guc::ef_search(), 64);
    }

    #[pg_test]
    fn set_ef_search_is_visible_to_the_extension() {
        Spi::run("SET brindle.ef_search = 200").expect("set");
        let shown = Spi::get_one::<String>("SHOW brindle.ef_search")
            .expect("SPI failed")
            .expect("null result");
        assert_eq!(shown, "200");
        // The Rust-side read is what a scan actually consults.
        assert_eq!(guc::ef_search(), 200);

        Spi::run("RESET brindle.ef_search").expect("reset");
        assert_eq!(guc::ef_search(), 64);
    }

    #[pg_test(
        error = "200000 is outside the valid range for parameter \"brindle.ef_search\" (1 .. 10000)"
    )]
    fn ef_search_rejects_out_of_range() {
        Spi::run("SET brindle.ef_search = 200000").expect("set");
    }

    #[pg_test(
        error = "0 is outside the valid range for parameter \"brindle.ef_search\" (1 .. 10000)"
    )]
    fn ef_search_rejects_zero() {
        Spi::run("SET brindle.ef_search = 0").expect("set");
    }
}
