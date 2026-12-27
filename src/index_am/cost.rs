//! What a search costs, as the planner should see it.
//!
//! Two questions, asked while a query is planned: how much of the index the search
//! will read, and whether it can return as many rows as the query wants.

use std::ptr;

use pgrx::list::PgList;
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

/// Whether the query could get fewer rows than it asks for, because a scan returns at
/// most `ef_search`.
///
/// # Safety
/// `root` and `path` must be the arguments of a running `amcostestimate`.
unsafe fn falls_short(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    ef_search: f64,
) -> bool {
    let Some(wanted) = rows_wanted(root) else {
        return true;
    };
    let kept = kept_outside(root, path);
    let left = ef_search * kept;
    // How many of its nearest rows pass a filter varies from one query to the next.
    // Two standard deviations of headroom, which is none when nothing is dropped, and
    // nothing said about less than a row.
    wanted >= left - 2.0 * (left * (1.0 - kept)).sqrt() + 1.0
}

/// How many rows the query takes from the scan, or `None` for all of them.
///
/// `None` also for a limit the planner cannot see, such as a parameter of a generic
/// plan. Postgres then goes on planning the query for each value, where the index can
/// win on a small one; a generic plan that used it would cut a large one short.
///
/// # Safety
/// `root` must come from a running `amcostestimate`.
unsafe fn rows_wanted(root: *mut pg_sys::PlannerInfo) -> Option<f64> {
    if (*root).limit_tuples > 0.0 {
        return Some((*root).limit_tuples);
    }
    // A subquery without a limit of its own is told of the one around it, however far
    // out that is. It holds only if every level hands on each row it reads.
    let query = &*(*root).parse;
    let limited = query.limitCount.is_null() && (*root).tuple_fraction >= 1.0;
    let mut level = root;
    while limited && !level.is_null() {
        let query = &*(*level).parse;
        let reads_on = !query.groupClause.is_null()
            || !query.groupingSets.is_null()
            || !query.distinctClause.is_null()
            || query.hasAggs
            || query.hasWindowFuncs
            || query.hasTargetSRFs;
        if reads_on || (level != root && has_filter(level)) {
            return None;
        }
        if !query.limitCount.is_null() {
            return Some((*root).tuple_fraction);
        }
        level = (*level).parent_root;
    }
    None
}

/// Whether the query at `level` filters what it reads. Whatever could be moved into a
/// subquery has been by the time that is planned.
///
/// # Safety
/// `level` must be the root of a query being planned.
unsafe fn has_filter(level: *mut pg_sys::PlannerInfo) -> bool {
    (1..(*level).simple_rel_array_size as usize).any(|i| {
        // SAFETY: the array has this many entries, some of them null.
        let rel = *(*level).simple_rel_array.add(i);
        !rel.is_null() && !(*rel).baserestrictinfo.is_null()
    })
}

/// The share of the scan's rows that pass the filters the index does not apply.
///
/// # Safety
/// `root` and `path` must be the arguments of a running `amcostestimate`.
unsafe fn kept_outside(root: *mut pg_sys::PlannerInfo, path: *mut pg_sys::IndexPath) -> f64 {
    let index = (*path).indexinfo;
    let mut inside = PgList::<pg_sys::RestrictInfo>::new();
    let mut all = PgList::<pg_sys::RestrictInfo>::new();
    for rinfo in PgList::<pg_sys::RestrictInfo>::from_pg((*index).indrestrictinfo).iter_ptr() {
        if pg_sys::is_redundant_with_indexclauses(rinfo, (*path).indexclauses) {
            inside.push(rinfo);
            all.push(rinfo);
        } else if !drops_no_near_row(root, path, (*rinfo).clause) {
            all.push(rinfo);
        }
    }
    if all.len() == inside.len() {
        return 1.0;
    }
    // Together, not the outside ones alone: extended statistics may know that a filter
    // on one column follows from a filter on the other.
    let share = |clauses: PgList<pg_sys::RestrictInfo>| {
        let join = pg_sys::JoinType::JOIN_INNER;
        // SAFETY: as for this function; these are clauses of the path's own table.
        unsafe { pg_sys::clauselist_selectivity(root, clauses.into_pg(), 0, join, ptr::null_mut()) }
    };
    (share(all) / share(inside).max(f64::MIN_POSITIVE)).min(1.0)
}

/// Whether `clause` can be true of too few rows only by there being no more: it asks
/// for a vector, which every row of a ranked scan has, or it caps the distance the scan
/// is ordered by, which drops the farthest.
///
/// # Safety
/// `root` and `path` must be the arguments of a running `amcostestimate`, and `clause`
/// a filter on the path's table.
unsafe fn drops_no_near_row(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    clause: *mut pg_sys::Expr,
) -> bool {
    let index = (*path).indexinfo;
    if (*clause).type_ == pg_sys::NodeTag::T_NullTest {
        let test = clause.cast::<pg_sys::NullTest>();
        return (*test).nulltesttype == pg_sys::NullTestType::IS_NOT_NULL
            && pg_sys::match_index_to_operand((*test).arg.cast(), 0, index);
    }
    if (*clause).type_ != pg_sys::NodeTag::T_OpExpr {
        return false;
    }
    let op = clause.cast::<pg_sys::OpExpr>();
    let args = PgList::<pg_sys::Node>::from_pg((*op).args);
    let distance = PgList::<pg_sys::Node>::from_pg((*path).indexorderbys).get_ptr(0);
    let (Some(left), Some(right), Some(distance)) = (args.get_ptr(0), args.get_ptr(1), distance)
    else {
        return false;
    };
    let (cap, comparisons) = if pg_sys::equal(left.cast(), distance.cast()) {
        (
            right,
            [
                pg_sys::BTLessStrategyNumber,
                pg_sys::BTLessEqualStrategyNumber,
            ],
        )
    } else if pg_sys::equal(right.cast(), distance.cast()) {
        (
            left,
            [
                pg_sys::BTGreaterStrategyNumber,
                pg_sys::BTGreaterEqualStrategyNumber,
            ],
        )
    } else {
        return false;
    };
    let table = (*(*index).rel).relid as i32;
    // One that differs from row to row is a filter like any other.
    !pg_sys::bms_is_member(table, pg_sys::pull_varnos(root, cap))
        && !pg_sys::contain_volatile_functions(cap)
        && PgList::<pg_sys::OpBtreeInterpretation>::from_pg(pg_sys::get_op_btree_interpretation(
            (*op).opno,
        ))
        .iter_ptr()
        .any(|meaning| comparisons.contains(&((*meaning).strategy as u32)))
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
    // `genericcostestimate` charges for the pages these rows would fill, some 14 rows to
    // a page at 128 dimensions, though a graph walk visits about a page for each. Left
    // so: a walk's pages are mostly in memory. Over tables of 1000 to a million rows,
    // this price made the planner choose the faster plan wherever the two were more than
    // a few milliseconds apart, but for one case near the line between them: 3000 rows of
    // 768 dimensions at `ef_search` 256, read whole in 36 ms where a search took 5.
    let mut costs = pg_sys::GenericCosts {
        numIndexTuples: rows_read(ef_search, matching.max(f64::MIN_POSITIVE)),
        // One walk however many values a list has. Left at 0, this would be read as
        // one descent for each.
        num_sa_scans: 1.0,
        ..Default::default()
    };
    pg_sys::genericcostestimate(root, &mut search, loop_count, &mut costs);

    let mut cost = costs.indexTotalCost;
    // Any other plan is better than an answer cut short.
    if falls_short(root, path, ef_search) {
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

    /// The nearest rows of `table`; `rest` is the query's `WHERE` and `LIMIT`, if any.
    fn nearest(table: &str, rest: &str) -> String {
        let (filter, limit) = rest.split_at(rest.find("LIMIT").unwrap_or(rest.len()));
        format!(
            "SELECT id::text FROM {table} {filter}
             ORDER BY embedding <-> ARRAY[1,2,3,4,5,6,7,8]::real[] {limit}"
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
            // However few rows it is expected to find: that is only an estimate.
            ("WHERE bucket = 3 LIMIT 65", 30),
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
        let query =
            |filter: &str, limit: i32| nearest("t_after", &format!("WHERE {filter} LIMIT {limit}"));
        // Of 64 rows these leave about 1, 6, 32 and 61.
        for (filter, limit) in [
            ("id <= 60", 10),
            ("id <= 300 AND bucket < 50", 10),
            ("id <= 1500", 32),
            ("id <= 2850", 64),
        ] {
            let query = query(filter, limit);
            assert!(!uses_index(&query), "{filter}");
            assert_eq!(lines(&query).len(), limit as usize, "{filter}");
        }
        for (filter, limit) in [
            ("id <= 1500", 10),
            ("id <= 2850", 40),
            ("id <> 5", 64),
            ("bucket < 50", 64),
        ] {
            assert!(uses_index(&query(filter, limit)), "{filter}");
        }
    }

    /// A prepared `LIMIT $1` starts out planned for each value. After five runs Postgres
    /// may settle on one plan for all of them, which must not be one that cuts short.
    #[pg_test]
    fn a_prepared_limit_is_answered_in_full_every_time() {
        create_table("t_later", 3000, 8, 1000);
        let prepare = |name: &str| {
            let query = nearest("t_later", "LIMIT $1");
            Spi::run(&format!("PREPARE {name}(int) AS {query}")).expect("prepare");
        };
        prepare("many");
        prepare("few");
        for run in 1..=8 {
            assert_eq!(lines("EXECUTE many(100)").len(), 100, "run {run}");
            assert_eq!(lines("EXECUTE few(10)").len(), 10, "run {run}");
        }
        assert!(uses_index("EXECUTE few(10)"));
        assert!(!uses_index(&nearest("t_later", "LIMIT (SELECT 100)")));
    }

    /// These read every row whatever the `LIMIT`, which the planner says in the same way
    /// as "not known".
    #[pg_test]
    fn a_limit_on_something_computed_from_every_row_is_not_cut_short() {
        create_table("t_all", 3000, 8, 1000);
        // Otherwise fetching every row through the index is too dear to be chosen.
        Spi::run("SET LOCAL random_page_cost = 0.01").expect("set");
        // `q` is the nearest-first order.
        for query in [
            "SELECT * FROM (SELECT (count(*) OVER ())::text FROM t_all ORDER BY q) s LIMIT 1",
            "SELECT * FROM (SELECT cardinality(array_agg(id ORDER BY q))::text FROM t_all) s
             LIMIT 1",
            "SELECT (count(*) OVER ())::text FROM t_all ORDER BY q LIMIT 1",
            "SELECT count(*)::text FROM (SELECT id FROM t_all ORDER BY q) s LIMIT 1",
            "SELECT (count(*) OVER ())::text FROM (SELECT id FROM t_all ORDER BY q) s LIMIT 1",
            "SELECT (count(*) OVER ())::text
             FROM (SELECT * FROM (SELECT id FROM t_all ORDER BY q) s OFFSET 0) s LIMIT 1",
            "SELECT cardinality(array_agg(id ORDER BY q))::text FROM t_all LIMIT 1",
        ] {
            let query = query.replace("q", "embedding <-> ARRAY[1,2,3,4,5,6,7,8]::real[]");
            assert!(!uses_index(&query), "{query}");
            assert_eq!(lines(&query), ["3000"], "{query}");
        }
    }

    #[pg_test]
    fn a_limit_around_a_subquery_counts() {
        create_table("t_inner", 3000, 8, 1000);
        let around =
            |limit: i32| format!("SELECT * FROM ({}) s LIMIT {limit}", nearest("t_inner", ""));
        assert!(uses_index(&around(10)));
        assert!(!uses_index(&around(100)));
        assert_eq!(lines(&around(100)).len(), 100);

        // The nearest 64 are all seen, which only the outer query knows.
        Spi::run(&format!(
            "CREATE TABLE t_seen AS {}; ANALYZE t_seen",
            nearest("t_inner", "LIMIT 100")
        ))
        .expect("create");
        let unseen = around(10).replace("LIMIT", "WHERE id NOT IN (SELECT id FROM t_seen) LIMIT");
        assert!(!uses_index(&unseen));
        assert_eq!(lines(&unseen).len(), 10);
    }

    /// Rows come nearest first, so a cap on the distance leaves out only rows after
    /// which there are no more to find. A floor is another matter.
    #[pg_test]
    fn a_cap_on_the_distance_does_not_rule_the_index_out() {
        create_table("t_cap", 3000, 8, 1000);
        let distance = "embedding <-> ARRAY[1,2,3,4,5,6,7,8]::real[]";
        let query = |filter: &str| nearest("t_cap", &format!("WHERE {filter} LIMIT 20"));
        for filter in ["$ < 900", "$ <= 900", "900 > $", "900::real >= $"] {
            assert!(
                uses_index(&query(&filter.replace('$', distance))),
                "{filter}"
            );
        }
        for filter in ["$ > 900", "900 < $", "$ < id"] {
            assert!(
                !uses_index(&query(&filter.replace('$', distance))),
                "{filter}"
            );
        }
    }

    /// Two columns, one of which says what the other can be. Taken as unrelated they
    /// would leave a two-hundredth of the scan's rows, and not the half they do.
    #[pg_test]
    fn statistics_on_related_columns_are_used() {
        create_table("t_pair", 3000, 8, 1000);
        Spi::run(
            "ALTER TABLE t_pair ADD half int;
             UPDATE t_pair SET half = bucket * 2 + (id / 100) % 2;
             SET LOCAL seq_page_cost = 100;
             ANALYZE t_pair",
        )
        .expect("alter");
        let query = nearest("t_pair", "WHERE bucket = 3 AND half = 6 LIMIT 10");
        assert!(!uses_index(&query));
        Spi::run("CREATE STATISTICS t_pair_s ON bucket, half FROM t_pair; ANALYZE t_pair")
            .expect("statistics");
        assert!(uses_index(&query));
    }

    /// A ranked scan leaves out rows without a vector, so asking for that drops nothing.
    #[pg_test]
    fn asking_for_rows_with_a_vector_does_not_rule_the_index_out() {
        create_table("t_full", 3000, 8, 1000);
        Spi::run(
            "CREATE TABLE t_gaps AS SELECT id, body, CASE id % 2 WHEN 1 THEN embedding END
                 AS embedding FROM t_full;
             CREATE INDEX ON t_gaps USING brindle (embedding);
             ANALYZE t_gaps",
        )
        .expect("create");
        let with = |filter: &str| nearest("t_gaps", &format!("WHERE {filter} LIMIT 64"));
        assert!(uses_index(&with("embedding IS NOT NULL")));
        assert_eq!(lines(&with("embedding IS NOT NULL")).len(), 64);
        assert!(!uses_index(&with("body IS NOT NULL AND id % 2 = 1")));
    }

    /// The choice depends on the setting, so a plan made under another value is dropped.
    #[pg_test]
    fn changing_ef_search_replans_a_prepared_query() {
        create_table("t_again", 3000, 8, 1000);
        let query = nearest("t_again", "LIMIT 65");
        // Without this, reading so small a table whole wins at 100 as well.
        Spi::run(&format!(
            "SET LOCAL seq_page_cost = 10; PREPARE again AS {query}"
        ))
        .expect("prepare");
        for (ef_search, index) in [(64, false), (100, true), (64, false)] {
            set_ef_search(ef_search);
            assert_eq!(uses_index("EXECUTE again"), index, "ef_search {ef_search}");
            assert_eq!(lines("EXECUTE again").len(), 65, "ef_search {ef_search}");
        }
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
