//! What a search costs, as the planner should see it.
//!
//! Two questions, asked while a query is planned: how much of the index the search
//! will read, and whether it can return as many rows as the query wants.

use pgrx::{pg_guard, pg_sys};

#[cfg(any(feature = "pg15", feature = "pg16"))]
use super::list_clauses;
use crate::guc;

/// Cost that takes an index path out of contention. Finite on purpose: the
/// planner derives an index path's run cost from `total - startup`, so two
/// infinities would leave it `NaN`, and a `NaN` cost compares equal to
/// everything — the path would then be dropped by luck of path ordering rather
/// than by being expensive. Matches Postgres' own `disable_cost`.
const DISABLED_COST: pg_sys::Cost = 1.0e10;

/// How many rows of the index a search is expected to read, of which a share
/// `matching` passes its filter.
///
/// A fit to pages read, which is about one a row, at `ef_search` 16 to 1024. It is
/// within a factor of two on 100 000 clustered rows and on SIFT1M, and of three on
/// uniform rows and with filters matching 50% to 0.1%. `m` changes it by less than
/// that, and the size of the table by less still, so neither is an input.
///
/// - A search keeps finding fewer new rows for each candidate as the beam widens.
/// - A filter that leaves less than a tenth of the rows makes it look further.
/// - It gives up at a multiple of `ef_search` however little it has found
///   (docs/FILTERING.md § 2).
fn rows_read(ef_search: f64, matching: f64) -> f64 {
    let unfiltered = 100.0 * ef_search.powf(0.65);
    let filtered = unfiltered * (0.1 / matching).max(1.0).powf(0.6);
    filtered.min(200.0 * ef_search)
}

/// How many rows the scan would have to return for the query to get all it asks for,
/// as far as the planner knows. The index conditions leave `in_index` rows; a filter
/// on any other column drops some of those afterwards.
///
/// # Safety
/// `root` and `path` must be the arguments of a running `amcostestimate`.
unsafe fn rows_wanted(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    in_index: f64,
) -> f64 {
    let matching = (*path).path.rows;
    // The two estimates of the same filter can differ by a rounding.
    let kept = match matching / in_index {
        share if share < 0.9 => share,
        _ => 1.0,
    };
    if (*root).limit_tuples > 0.0 {
        return matching.min((*root).limit_tuples) / kept;
    }
    let limit = (*(*root).parse).limitCount;
    let unlimited = limit.is_null()
        || ((*limit).type_ == pg_sys::NodeTag::T_Const
            && (*limit.cast::<pg_sys::Const>()).constisnull);
    if unlimited {
        matching / kept
    } else {
        // A limit the planner cannot see yet, such as a parameter of a generic plan.
        // Most are small, so the index gets the benefit of the doubt.
        0.0
    }
}

// Signature fixed by the index AM ABI.
#[allow(clippy::too_many_arguments)]
#[pg_guard]
pub(super) unsafe extern "C-unwind" fn amcostestimate(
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

    // Priced as given only to learn how many rows the filter leaves.
    let mut costs = pg_sys::GenericCosts::default();
    pg_sys::genericcostestimate(root, path, loop_count, &mut costs);
    let selectivity = costs.indexSelectivity;

    let mut index = *(*path).indexinfo;
    let (table_rows, table_pages) = ((*index.rel).tuples, f64::from((*index.rel).pages));
    if table_rows > 0.0 {
        // A table keeps long vectors out of line, and the planner leaves those pages
        // out of the price of reading it. The index has them inline. Counting them
        // here alone would make a full scan look cheap just where it is slowest.
        let pages = index.tuples * table_pages / table_rows;
        index.pages = f64::from(index.pages).min(pages.ceil()) as pg_sys::BlockNumber;
    }
    // A partial index holds only part of the table.
    let matching = selectivity * table_rows / index.tuples.max(1.0);

    let mut search = *path;
    search.indexinfo = &mut index;
    // This version charges for one descent a value of a list and cannot be told
    // otherwise.
    #[cfg(any(feature = "pg15", feature = "pg16"))]
    {
        search.indexclauses = list_clauses::without_lists((*path).indexclauses);
    }
    let ef_search = guc::ef_search() as f64;
    let mut costs = pg_sys::GenericCosts {
        numIndexTuples: rows_read(ef_search, matching.max(f64::MIN_POSITIVE)),
        // One walk however many values a list has. Left at 0, this would be read as
        // one descent for each.
        num_sa_scans: 1.0,
        ..Default::default()
    };
    pg_sys::genericcostestimate(root, &mut search, loop_count, &mut costs);

    let mut cost = costs.indexTotalCost;
    // A scan returns at most `ef_search` rows. If the query wants more, any other plan
    // is better than an answer cut short.
    if rows_wanted(root, path, selectivity * table_rows) > ef_search {
        cost += DISABLED_COST;
    }
    // The search runs to completion before the first tuple comes back, so the
    // startup cost is the whole index cost.
    *index_startup_cost = cost;
    *index_total_cost = cost;
    *index_selectivity = selectivity;
    *index_correlation = costs.indexCorrelation;
    *index_pages = costs.numIndexPages;
}

#[cfg(any(test, feature = "pg_test"))]
#[pgrx::pg_schema]
mod tests {
    use pgrx::prelude::*;

    /// `body` is how many bytes each row carries besides its vector. A thousand make
    /// even a small table cost more to read than to search.
    fn create_table(table: &str, rows: i32, dims: i32, body: i32) {
        Spi::run(&format!(
            "CREATE TABLE {table} (id int, bucket int, embedding real[], body text STORAGE PLAIN);
             INSERT INTO {table}
             SELECT i, i % 100, ARRAY(SELECT ((i * (2 * d + 3) + d * d * 7) % 1009)::real
                                      FROM generate_series(1, {dims}) d ORDER BY d),
                    repeat('x', {body})
             FROM generate_series(1, {rows}) i;
             CREATE INDEX {table}_idx ON {table} USING brindle (embedding, bucket);
             ANALYZE {table}",
        ))
        .expect("create");
    }

    fn lines(sql: &str) -> Vec<String> {
        Spi::connect(|client| {
            client
                .select(sql, None, &[])
                .expect("select")
                .filter_map(|row| row.get::<String>(1).expect("text"))
                .collect()
        })
    }

    fn uses_index(query: &str) -> bool {
        let plan = lines(&format!("EXPLAIN (COSTS OFF) {query}")).join("\n");
        plan.contains("Order By: (embedding <-> ")
    }

    /// The nearest rows of `table`; `rest` is what follows the `ORDER BY`.
    fn nearest(table: &str, rest: &str) -> String {
        format!(
            "SELECT id::text FROM {table}
             ORDER BY embedding <-> ARRAY[1,2,3,4,5,6,7,8]::real[] {rest}"
        )
    }

    fn set_ef_search(value: i32) {
        Spi::run(&format!("SET LOCAL brindle.ef_search = {value}")).expect("set");
    }

    #[pg_test]
    fn a_small_limit_uses_the_index_unless_the_table_is_tiny() {
        create_table("t_big", 3000, 8, 1000);
        create_table("t_tiny", 60, 8, 1000);
        assert!(uses_index(&nearest("t_big", "LIMIT 10")));
        assert!(!uses_index(&nearest("t_tiny", "LIMIT 10")));
    }

    /// A scan returns at most `ef_search` rows, so a query for more has to be answered
    /// some other way, and be answered in full.
    #[pg_test]
    fn a_query_for_more_rows_than_a_scan_returns_is_not_cut_short() {
        create_table("t_more", 3000, 8, 1000);
        for (rest, rows) in [
            ("LIMIT 65", 65),
            ("LIMIT 10 OFFSET 60", 10),
            ("LIMIT 2000", 2000),
            ("LIMIT ALL", 3000),
            ("", 3000),
        ] {
            let query = nearest("t_more", rest);
            assert!(!uses_index(&query), "{rest:?} used the index");
            assert_eq!(lines(&query).len(), rows, "{rest:?}");
        }
        for rest in ["LIMIT 64", "LIMIT 4 OFFSET 60"] {
            assert!(uses_index(&nearest("t_more", rest)), "{rest}");
        }

        // Reading so small a table whole is cheaper than searching this widely.
        Spi::run("SET LOCAL enable_seqscan = off; SET LOCAL enable_sort = off").expect("set");
        set_ef_search(100);
        let query = nearest("t_more", "LIMIT 65");
        assert!(uses_index(&query));
        assert_eq!(lines(&query).len(), 65);

        // Out of contention is not out of reach.
        assert!(uses_index(&nearest("t_more", "")));
    }

    /// `id` is not in the index, so the scan's rows are filtered after it has stopped.
    #[pg_test]
    fn a_filter_outside_the_index_is_not_cut_short() {
        create_table("t_after", 3000, 8, 1000);
        let query = |filter: &str| {
            nearest("t_after", "LIMIT 10").replace("ORDER", &format!("WHERE {filter} ORDER"))
        };
        // Of 64 rows, about one would be left.
        for filter in ["id <= 60", "id <= 300 AND bucket < 50"] {
            assert!(!uses_index(&query(filter)), "{filter}");
            assert_eq!(lines(&query(filter)).len(), 10, "{filter}");
        }
        for filter in ["id <= 1500", "bucket < 50"] {
            assert!(uses_index(&query(filter)), "{filter}");
        }
    }

    #[pg_test]
    fn a_limit_not_known_yet_does_not_rule_the_index_out() {
        create_table("t_later", 3000, 8, 1000);
        Spi::run(&format!(
            "SET LOCAL plan_cache_mode = force_generic_plan;
             PREPARE later(int) AS {}",
            nearest("t_later", "LIMIT $1")
        ))
        .expect("prepare");
        assert!(uses_index("EXECUTE later(10)"));
        assert!(uses_index(&nearest("t_later", "LIMIT (SELECT 10)")));
    }

    /// Vectors this long are stored outside the table's own pages, and the planner
    /// does not count them when it prices a full scan.
    #[pg_test]
    fn long_vectors_do_not_make_a_full_scan_look_cheap() {
        create_table("t_long", 300, 600, 0);
        set_ef_search(1);
        let query = nearest("t_long", "LIMIT 1").replace(
            "ARRAY[1,2,3,4,5,6,7,8]::real[]",
            "ARRAY(SELECT d::real FROM generate_series(1, 600) d)",
        );
        assert!(uses_index(&query));
    }

    #[pg_test]
    fn a_wider_or_more_selective_search_costs_more() {
        create_table("t_price", 3000, 8, 1000);
        Spi::run("SET LOCAL enable_seqscan = off").expect("set");
        // `LIMIT 1`, so that no `ef_search` here is too low for it.
        let price = |filter: &str| {
            let plan = lines(&format!(
                "EXPLAIN SELECT id FROM t_price WHERE {filter}
                 ORDER BY embedding <-> ARRAY[1,2,3,4,5,6,7,8]::real[] LIMIT 1"
            ));
            let scan = plan.iter().find(|line| line.contains("t_price_idx"));
            let scan = scan.unwrap_or_else(|| panic!("no index scan: {plan:?}"));
            let startup = scan
                .split("cost=")
                .nth(1)
                .and_then(|s| s.split("..").next());
            startup.expect("a cost").parse::<f64>().expect("a number")
        };
        let prices: Vec<f64> = [4, 16, 64]
            .iter()
            .map(|&ef_search| {
                set_ef_search(ef_search);
                price("true")
            })
            .collect();
        assert!(prices.windows(2).all(|p| p[0] < p[1]), "{prices:?}");
        set_ef_search(16);
        let (all, half, few) = (price("true"), price("bucket < 50"), price("bucket = 3"));
        assert!(half < all * 1.2 && few > all * 2.0, "{all}, {half}, {few}");
    }

    /// Pages read by a search, averaged over 20 queries: 100 000 clustered rows and
    /// SIFT1M, both 128 dimensions with `m` 16, then filters on 100 000 rows.
    #[test]
    fn the_fit_is_near_what_was_measured() {
        for (matching, pages) in [
            (1.0, [567.0, 1111.0, 1876.0, 4776.0]),
            (1.0, [693.0, 1807.0, 5510.0, 16955.0]),
            (1.0, [835.0, 2477.0, 7624.0, 23298.0]),
            (0.5, [466.0, 832.0, 1562.0, 5616.0]),
            (0.1, [470.0, 896.0, 2786.0, 10002.0]),
            (0.1, [1332.0, 2320.0, 4169.0, 13332.0]),
            (0.01, [1319.0, 3713.0, 12103.0, 54281.0]),
            (0.01, [2186.0, 4852.0, 10528.0, 28559.0]),
            (0.001, [3532.0, 13491.0, 35531.0, 79340.0]),
        ] {
            for (ef_search, measured) in [16.0, 64.0, 256.0, 1024.0].into_iter().zip(pages) {
                let ratio = super::rows_read(ef_search, matching) / measured;
                assert!(
                    (1.0 / 3.0..3.0).contains(&ratio),
                    "ef_search {ef_search}, {matching} matching: {ratio}"
                );
            }
        }
    }
}
