//! `IN` lists on Postgres 16.
//!
//! Before version 17 the planner takes a list on any index column but the first to
//! mean that the scan's output is out of order: a btree would descend once for each
//! value. So it leaves lists out of every scan it wants for its order, which is
//! every distance search, and the executor applies them to the results.
//!
//! This index tests a list as a whole during its one walk, and the order holds. So
//! the lists are put back while the path is being priced. By then its order is
//! settled, and it has not yet been compared with any other: added later, an index
//! that holds the filtered column could already have lost to one that does not.

use pgrx::list::PgList;
use pgrx::{pg_sys, PgBox};

/// Add to a distance-ordered `path` the list clauses its index can test.
///
/// A path being priced again has them already, and is left as it is.
///
/// # Safety
/// `root` and `path` must be the arguments of a running `amcostestimate`.
pub unsafe fn restore(root: *mut pg_sys::PlannerInfo, path: *mut pg_sys::IndexPath) {
    let index = (*path).indexinfo;
    // The planner may be holding the same list for another path.
    let mut clauses =
        PgList::<pg_sys::IndexClause>::from_pg(pg_sys::list_copy((*path).indexclauses));
    for rinfo in PgList::<pg_sys::RestrictInfo>::from_pg((*index).indrestrictinfo).iter_ptr() {
        if clauses.iter_ptr().any(|clause| (*clause).rinfo == rinfo) {
            continue;
        }
        let Some(column) = column_of_list(root, index, rinfo) else {
            continue;
        };
        let mut quals = PgList::<pg_sys::RestrictInfo>::new();
        quals.push(rinfo);
        let mut clause = PgBox::<pg_sys::IndexClause>::alloc_node(pg_sys::NodeTag::T_IndexClause);
        clause.rinfo = rinfo;
        clause.indexquals = quals.into_pg();
        clause.lossy = false;
        clause.indexcol = column as pg_sys::AttrNumber;
        clauses.push(clause.into_pg());
    }
    (*path).indexclauses = clauses.into_pg();
}

/// The index column, counted from 0, that `rinfo` compares with a list, if the index
/// can test it. The conditions are those of `match_clause_to_index` and
/// `match_saopclause_to_indexcol` in Postgres's `indxpath.c`.
///
/// # Safety
/// As [`restore`]; `index` and `rinfo` must belong to the path.
unsafe fn column_of_list(
    root: *mut pg_sys::PlannerInfo,
    index: *mut pg_sys::IndexOptInfo,
    rinfo: *mut pg_sys::RestrictInfo,
) -> Option<usize> {
    let clause = (*rinfo).clause.cast::<pg_sys::Node>();
    if (*rinfo).pseudoconstant || (*clause).type_ != pg_sys::NodeTag::T_ScalarArrayOpExpr {
        return None;
    }
    let list = clause.cast::<pg_sys::ScalarArrayOpExpr>();
    let args = PgList::<pg_sys::Node>::from_pg((*list).args);
    let (column, values) = (args.get_ptr(0)?, args.get_ptr(1)?);
    let table = (*index).rel;
    if !(*list).useOr
        || !pg_sys::restriction_is_securely_promotable(rinfo, table)
        || pg_sys::bms_is_member((*table).relid as i32, pg_sys::pull_varnos(root, values))
        || pg_sys::contain_volatile_functions(values)
    {
        return None;
    }
    // Column 0 is the vector.
    (1..(*index).nkeycolumns as usize).find(|&i| {
        // SAFETY: these arrays have an entry for each key column.
        let collation = *(*index).indexcollations.add(i);
        pg_sys::match_index_to_operand(column, i as i32, index)
            && (collation == pg_sys::InvalidOid || collation == (*list).inputcollid)
            && pg_sys::op_in_opfamily((*list).opno, *(*index).opfamily.add(i))
    })
}

/// [`genericcostestimate`](pg_sys::genericcostestimate) for a path that may carry
/// lists. This version of it charges for one descent a value and cannot be told
/// otherwise, so the walk is priced without them.
///
/// # Safety
/// As [`restore`].
pub unsafe fn cost(
    root: *mut pg_sys::PlannerInfo,
    path: *mut pg_sys::IndexPath,
    loop_count: f64,
    costs: &mut pg_sys::GenericCosts,
) {
    pg_sys::genericcostestimate(root, path, loop_count, costs);
    let selectivity = costs.indexSelectivity;

    let mut scalars = PgList::<pg_sys::IndexClause>::new();
    for clause in PgList::<pg_sys::IndexClause>::from_pg((*path).indexclauses).iter_ptr() {
        let compared = (*(*clause).rinfo).clause.cast::<pg_sys::Node>();
        if (*compared).type_ != pg_sys::NodeTag::T_ScalarArrayOpExpr {
            scalars.push(clause);
        }
    }
    let mut walk = *path;
    walk.indexclauses = scalars.into_pg();
    pg_sys::genericcostestimate(root, &mut walk, loop_count, costs);
    costs.indexSelectivity = selectivity;
}
