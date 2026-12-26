//! How many threads a build may use, and what a backend has to do about them.
//!
//! The threads run only code from the core crate, which cannot call Postgres, and
//! every one of them has ended whenever Postgres code runs. See
//! [`brindle_core::hnsw::build`].

use core::mem::MaybeUninit;

use brindle_core::hnsw::build::Host;
use pgrx::pg_sys;

/// The threads that may help this backend build an index on `heap`, going by the
/// settings that limit Postgres's own parallel index builds: the table's
/// `parallel_workers` if it has one, never more than either
/// `max_parallel_maintenance_workers` or `max_parallel_workers`.
///
/// # Safety
/// `heap` must be an open table or materialized view.
pub(crate) unsafe fn helpers(heap: pg_sys::Relation) -> usize {
    let limit = pg_sys::max_parallel_maintenance_workers.min(pg_sys::max_parallel_workers);
    // SAFETY: the options of a table are a StdRdOptions, or null if none was ever
    // set. This is what the RelationGetParallelWorkers macro reads.
    let table = (*heap).rd_options.cast::<pg_sys::StdRdOptions>().as_ref();
    let wanted = table.map_or(-1, |options| options.parallel_workers);
    let helpers = if wanted < 0 { limit } else { wanted.min(limit) };
    usize::try_from(helpers).unwrap_or(0)
}

/// The backend a build runs in.
pub(crate) struct Backend;

impl Host for Backend {
    /// A thread starts with the signal mask of the one that starts it. With every
    /// signal blocked for that moment, all of them go on being delivered to the
    /// backend's own thread, whose handlers expect nothing else.
    fn starting(&self, start: &mut dyn FnMut()) {
        let mut all = MaybeUninit::<libc::sigset_t>::uninit();
        let mut before = MaybeUninit::<libc::sigset_t>::uninit();
        // SAFETY: sigfillset initializes `all`, and pthread_sigmask `before`, which is
        // used only if it says it did.
        unsafe {
            libc::sigfillset(all.as_mut_ptr());
            if libc::pthread_sigmask(libc::SIG_SETMASK, all.as_ptr(), before.as_mut_ptr()) != 0 {
                // The build goes on alone.
                return;
            }
            start();
            libc::pthread_sigmask(libc::SIG_SETMASK, before.as_ptr(), core::ptr::null_mut());
        }
    }

    /// A batch of rows can take seconds with large build parameters, too long to
    /// leave a cancelled query running.
    fn is_waiting(&self) -> bool {
        // SAFETY: a plain integer, which signal handlers set on this very thread.
        unsafe { core::ptr::read_volatile(&raw const pg_sys::InterruptPending) != 0 }
    }

    fn attend(&self) {
        pgrx::check_for_interrupts();
    }
}

#[cfg(any(test, feature = "pg_test"))]
#[pgrx::pg_schema]
mod tests {
    use pgrx::prelude::*;
    use pgrx::PgRelation;

    #[pg_test]
    fn helpers_follow_the_settings_postgres_has_for_parallel_builds() {
        Spi::run("CREATE TABLE t_helpers (id int)").expect("create");
        for (change, expected) in [
            ("SET LOCAL max_parallel_maintenance_workers = 4", 4),
            ("SET LOCAL max_parallel_workers = 3", 3),
            ("ALTER TABLE t_helpers SET (fillfactor = 90)", 3),
            ("ALTER TABLE t_helpers SET (parallel_workers = 2)", 2),
            ("ALTER TABLE t_helpers SET (parallel_workers = 9)", 3),
            ("SET LOCAL max_parallel_maintenance_workers = 0", 0),
            ("SET LOCAL max_parallel_maintenance_workers = 4", 3),
            ("ALTER TABLE t_helpers SET (parallel_workers = 0)", 0),
            ("ALTER TABLE t_helpers RESET (parallel_workers)", 3),
            ("SET LOCAL max_parallel_workers = 0", 0),
        ] {
            Spi::run(change).expect("change a setting");
            // SAFETY: the table exists and stays open until the end of the statement.
            let helpers = unsafe {
                let table = PgRelation::open_with_name("t_helpers").expect("open");
                super::helpers(table.as_ptr())
            };
            assert_eq!(helpers, expected, "after {change}");
        }
    }
}
