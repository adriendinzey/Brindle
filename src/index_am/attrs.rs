//! Filterable attribute columns: the bridge between a SQL `WHERE` clause and
//! [`brindle_core::filter::Predicate`].
//!
//! The vector is key column 1; every key column after it is a *filterable
//! attribute*, stored inline beside the vector so traversal can test a predicate
//! without touching the heap (`docs/FILTERING.md` Tier 1).
//!
//! They are key columns rather than `INCLUDE` columns for one reason: Postgres
//! matches a `WHERE` clause to an index column only if that column is part of
//! the search key. An `INCLUDE` column is payload — it can serve an index-only
//! scan, but a qual on it never reaches the access method, so the planner leaves
//! it as an executor `Filter` and the scan is post-filtered. That is the
//! behaviour this index exists to improve on, so the attributes have to be keys.

use brindle_core::filter::{Atom, AttrValue, Predicate};
use pgrx::datum::FromDatum;
use pgrx::prelude::*;
use pgrx::varlena::varlena_to_byte_slice;
use pgrx::PgTupleDesc;
use std::ffi::CStr;
use std::ops::Bound;

/// Strategy numbers for attribute operator classes, following the btree
/// convention so the declarations read the way a reader expects.
const STRATEGY_LT: u16 = 1;
const STRATEGY_LE: u16 = 2;
const STRATEGY_EQ: u16 = 3;
const STRATEGY_GE: u16 = 4;
const STRATEGY_GT: u16 = 5;

/// The highest strategy number any brindle operator class uses.
pub const MAX_STRATEGY: u16 = STRATEGY_GT;

/// How many key columns follow the vector.
///
/// # Safety
/// `index` must be an open brindle index relation.
pub unsafe fn count(index: pg_sys::Relation) -> usize {
    ((*(*index).rd_index).indnkeyatts as usize).saturating_sub(1)
}

/// The type an attribute column was declared to hold, by its position among the
/// attribute columns (0-based, so column 0 is index key column 2).
///
/// Read from `rd_opcintype` rather than the tuple descriptor: it is the type the
/// operator class was declared for, which is the same type the scan keys will
/// carry.
///
/// # Safety
/// `index` must be an open brindle index relation and `col` within [`count`].
unsafe fn column_type(index: pg_sys::Relation, col: usize) -> pg_sys::Oid {
    *(*index).rd_opcintype.add(col + 1)
}

/// Convert one attribute datum to the core's value type.
///
/// `None` means the type is not one this index can filter on, which is a build
/// error rather than something to paper over — a predicate that silently matched
/// nothing would be worse than refusing the column.
///
/// `typoid` is an operator class's type, so `varchar` and domains arrive as the
/// type they share a class with, and every enum as `anyenum`.
///
/// # Safety
/// `datum` must be a valid datum of type `typoid`, or `is_null` must be true.
pub unsafe fn value_from_datum(
    typoid: pg_sys::Oid,
    datum: pg_sys::Datum,
    is_null: bool,
) -> Option<AttrValue> {
    if is_null {
        // Stored, not skipped: a row whose attribute is NULL still occupies a
        // node, and `AttrValue::Null` is what makes every atom fail for it —
        // matching SQL, where a comparison against NULL is never true.
        return Some(AttrValue::Null);
    }
    let value = match typoid {
        pg_sys::BOOLOID => AttrValue::Int(bool::from_datum(datum, false)? as i64),
        pg_sys::INT2OID => AttrValue::Int(i16::from_datum(datum, false)? as i64),
        pg_sys::INT4OID => AttrValue::Int(i32::from_datum(datum, false)? as i64),
        pg_sys::INT8OID => AttrValue::Int(i64::from_datum(datum, false)?),
        pg_sys::FLOAT4OID => AttrValue::Float(f32::from_datum(datum, false)? as f64),
        pg_sys::FLOAT8OID => AttrValue::Float(f64::from_datum(datum, false)?),
        // Days, and microseconds, since 2000-01-01. `infinity` and `-infinity` are
        // the largest and smallest integers, so they order as SQL orders them.
        pg_sys::DATEOID => AttrValue::Int(i32::from_datum(datum, false)? as i64),
        pg_sys::TIMESTAMPOID | pg_sys::TIMESTAMPTZOID => {
            AttrValue::Int(i64::from_datum(datum, false)?)
        }
        // A label's OID, which outlives renaming the label and `pg_upgrade`.
        pg_sys::ANYENUMOID => {
            AttrValue::Int(pg_sys::Oid::from_datum(datum, false)?.to_u32() as i64)
        }
        pg_sys::TEXTOID => hash_varlena(datum),
        // SAFETY: a uuid datum points at its 16 bytes.
        pg_sys::UUIDOID => hash(core::slice::from_raw_parts(datum.cast_mut_ptr::<u8>(), 16)),
        _ => return None,
    };
    Some(value)
}

/// Whether values of this type are stored as a hash, so that a match only means
/// the real values *may* be equal and the executor has to compare them.
fn is_hashed(typoid: pg_sys::Oid) -> bool {
    matches!(typoid, pg_sys::TEXTOID | pg_sys::UUIDOID)
}

/// Whether what is stored for this type can be ordered the way SQL orders it. A
/// hash and an enum label's OID cannot.
fn is_ordered(typoid: pg_sys::Oid) -> bool {
    !is_hashed(typoid) && typoid != pg_sys::ANYENUMOID
}

fn hash(bytes: &[u8]) -> AttrValue {
    #[cfg(any(test, feature = "pg_test"))]
    if tests::EVERY_HASH_COLLIDES.load(core::sync::atomic::Ordering::Relaxed) {
        return AttrValue::Int(0);
    }
    AttrValue::from_bytes(bytes)
}

/// Hash a variable-length datum's contents, wherever they are stored.
///
/// # Safety
/// `datum` must be a non-null variable-length value.
unsafe fn hash_varlena(datum: pg_sys::Datum) -> AttrValue {
    let stored = datum.cast_mut_ptr::<pg_sys::varlena>();
    let plain = pg_sys::pg_detoast_datum_packed(stored);
    let value = hash(varlena_to_byte_slice(plain));
    if plain != stored {
        // A build calls this for every row in one memory context.
        pg_sys::pfree(plain.cast());
    }
    value
}

/// Refuse an index whose attribute columns it could not filter correctly, or at all.
///
/// Under a nondeterministic collation `=` can hold between different bytes, which
/// hash differently. The index would miss those rows, and no recheck can bring back
/// a row that was never returned.
///
/// Postgres also offers the text class to any type that casts to text for free,
/// `citext` among them. Such a type has an `=` of its own, which is not in the class,
/// so the index would be built and then never be given a filter.
///
/// # Safety
/// `index` must be an open brindle index relation.
pub unsafe fn check_columns(index: pg_sys::Relation) {
    let columns = PgTupleDesc::from_pg_unchecked((*index).rd_att);
    for col in 0..count(index) {
        if column_type(index, col) == pg_sys::TEXTOID {
            let declared = columns
                .get(col + 1)
                .map_or(pg_sys::InvalidOid, |c| c.atttypid);
            if !matches!(
                pg_sys::getBaseType(declared),
                pg_sys::TEXTOID | pg_sys::VARCHAROID
            ) {
                let name = CStr::from_ptr(pg_sys::format_type_be(declared)).to_string_lossy();
                ereport!(
                    ERROR,
                    PgSqlErrorCode::ERRCODE_FEATURE_NOT_SUPPORTED,
                    format!(
                        "brindle: column {} of the index has type {name}, which has its own \
                         comparisons and cannot be filtered on",
                        col + 2
                    ),
                    "Index the value as text, as in (col::text), and filter on the same \
                     expression."
                );
            }
        }
        let collation = *(*index).rd_indcollation.add(col + 1);
        if collation != pg_sys::InvalidOid && !pg_sys::get_collation_isdeterministic(collation) {
            ereport!(
                ERROR,
                PgSqlErrorCode::ERRCODE_FEATURE_NOT_SUPPORTED,
                format!(
                    "brindle: column {} of the index has a nondeterministic collation, \
                     which cannot be filtered on",
                    col + 2
                ),
                "Leave the column out of the index, or give it a deterministic \
                 collation there, such as COLLATE \"C\"."
            );
        }
    }
}

/// Whether what is stored for two types means the same thing, so they compare.
///
/// Sharing an [`AttrValue`] variant is not enough: a date counts days and a
/// timestamp microseconds. The operator families keep integers with integers,
/// floats with floats and every other type with itself, so this only ever refuses
/// a pairing someone added later without teaching [`value_from_datum`] about it.
fn same_family(a: pg_sys::Oid, b: pg_sys::Oid) -> bool {
    let integral = |t: pg_sys::Oid| {
        matches!(
            t,
            pg_sys::BOOLOID | pg_sys::INT2OID | pg_sys::INT4OID | pg_sys::INT8OID
        )
    };
    let floating = |t: pg_sys::Oid| matches!(t, pg_sys::FLOAT4OID | pg_sys::FLOAT8OID);
    a == b || (integral(a) && integral(b)) || (floating(a) && floating(b))
}

/// Read the attribute row for one heap tuple, in key-column order.
///
/// `values`/`isnull` are the arrays Postgres passes to a build callback or
/// `aminsert`, which hold one entry per index column with the vector first.
///
/// # Safety
/// `values` and `isnull` must each have at least `count(index) + 1` entries.
pub unsafe fn row_from_datums(
    index: pg_sys::Relation,
    values: *mut pg_sys::Datum,
    isnull: *mut bool,
) -> Vec<AttrValue> {
    let n = count(index);
    let mut row = Vec::with_capacity(n);
    for col in 0..n {
        let typoid = column_type(index, col);
        // Column 0 of the attribute row is index column 2, hence the offset.
        let datum = *values.add(col + 1);
        let is_null = *isnull.add(col + 1);
        match value_from_datum(typoid, datum, is_null) {
            Some(value) => row.push(value),
            None => error!(
                "brindle: column {} of the index has type {}, which cannot be filtered on",
                col + 2,
                typoid.to_u32()
            ),
        }
    }
    row
}

/// What a scan's keys became, and whether the executor still has to check them.
pub struct PushedPredicate {
    /// The atoms traversal can test for itself.
    pub predicate: Predicate,
    /// True when at least one key could not be represented, or was only compared
    /// by hash, so the rows this scan returns are a *superset* of the ones the
    /// query wants.
    ///
    /// Either way the conjunction only ever gets wider, so the index still
    /// returns every matching row — never fewer. Postgres is told to recheck,
    /// which is what keeps a qual this AM cannot express from becoming a wrong
    /// answer rather than merely a slower one.
    pub recheck: bool,
}

/// Translate one scan key into an atom over the attribute row.
///
/// `None` means "this AM cannot express it", which the caller turns into a
/// recheck — never into a silently dropped filter.
///
/// # Safety
/// `key` must be an initialized scan key belonging to `index`.
unsafe fn atom_from_key(index: pg_sys::Relation, key: &pg_sys::ScanKeyData) -> Option<Atom> {
    let flags = key.sk_flags as u32;
    // A row-wise comparison, a ScalarArrayOp, or an ordering key is not a simple
    // scalar test; `amsearchnulls = false` should keep NULL keys away, but a
    // NULL argument makes every strict comparison unknown, so it is refused here
    // too rather than being read as a value.
    if flags & (pg_sys::SK_ISNULL | pg_sys::SK_ROW_HEADER | pg_sys::SK_SEARCHARRAY) != 0 {
        return None;
    }
    // Column 1 is the vector; a key on it is an ordering key, handled elsewhere.
    let col = (key.sk_attno as usize).checked_sub(2)?;
    if col >= count(index) {
        return None;
    }
    // Read the argument as *its own* type, not the column's. A cross-type
    // operator — `bigint_col = 7`, where the literal is `int4` — carries the
    // right-hand type in `sk_subtype`, and reading that datum as the column's
    // type would reinterpret four bytes as eight. `value_from_datum` refusing an
    // unknown type is what keeps this safe if the families ever gain a member
    // this code does not know.
    let arg_type = if key.sk_subtype == pg_sys::InvalidOid {
        column_type(index, col)
    } else {
        key.sk_subtype
    };
    let value = value_from_datum(arg_type, key.sk_argument, false)?;
    // Both sides must count in the same unit, or the comparison is not one the core
    // can make: an `Int` never orders against a `Float`, so such an atom would
    // silently match nothing rather than fail. The operator families never pair
    // types like that, nor declare an order for one that has none here, so this
    // guards against a member added later rather than a case reachable today.
    if !same_family(column_type(index, col), arg_type)
        || (key.sk_strategy != STRATEGY_EQ && !is_ordered(arg_type))
    {
        return None;
    }

    let atom = match key.sk_strategy {
        STRATEGY_EQ => Atom::Eq { col, value },
        STRATEGY_LT => Atom::Range {
            col,
            lo: Bound::Unbounded,
            hi: Bound::Excluded(value),
        },
        STRATEGY_LE => Atom::Range {
            col,
            lo: Bound::Unbounded,
            hi: Bound::Included(value),
        },
        STRATEGY_GT => Atom::Range {
            col,
            lo: Bound::Excluded(value),
            hi: Bound::Unbounded,
        },
        STRATEGY_GE => Atom::Range {
            col,
            lo: Bound::Included(value),
            hi: Bound::Unbounded,
        },
        _ => return None,
    };
    Some(atom)
}

/// Assemble the predicate a scan's keys describe.
///
/// # Safety
/// `keys` must hold `nkeys` initialized scan keys belonging to `index`.
pub unsafe fn predicate_from_keys(
    index: pg_sys::Relation,
    keys: pg_sys::ScanKey,
    nkeys: usize,
) -> PushedPredicate {
    let mut atoms = Vec::new();
    let mut recheck = false;
    for i in 0..nkeys {
        // SAFETY: the caller guarantees `nkeys` initialized keys at `keys`.
        let key = &*keys.add(i);
        match atom_from_key(index, key) {
            Some(atom) => {
                // `atom_from_key` checked that the key is on an attribute column.
                recheck |= is_hashed(column_type(index, key.sk_attno as usize - 2));
                atoms.push(atom);
            }
            None => recheck = true,
        }
    }
    let predicate = if atoms.is_empty() {
        Predicate::All
    } else {
        Predicate::And(atoms)
    };
    PushedPredicate { predicate, recheck }
}

// One operator class per filterable type. They declare comparisons only: the
// access method never calls a support function on an attribute column, so none
// is required. Each is DEFAULT for its type, so `USING brindle (embedding, col)`
// resolves without the user naming a class.
//
// `float4`/`float8` included. The core orders floats the way PostgreSQL's btree
// does — `'NaN' = 'NaN'` true, NaN above every other value — so a comparison on
// a float column returns the same rows through this index as through a
// sequential scan, whether the NaN is a stored value or the bound. See
// `AttrValue`.
extension_sql!(
    r#"
CREATE OPERATOR FAMILY brindle_integer_ops USING brindle;
CREATE OPERATOR FAMILY brindle_float_ops USING brindle;

CREATE OPERATOR CLASS brindle_int2_ops DEFAULT FOR TYPE int2
    USING brindle FAMILY brindle_integer_ops AS OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_int4_ops DEFAULT FOR TYPE int4
    USING brindle FAMILY brindle_integer_ops AS OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_int8_ops DEFAULT FOR TYPE int8
    USING brindle FAMILY brindle_integer_ops AS OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_float4_ops DEFAULT FOR TYPE float4
    USING brindle FAMILY brindle_float_ops AS OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_float8_ops DEFAULT FOR TYPE float8
    USING brindle FAMILY brindle_float_ops AS OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_bool_ops DEFAULT FOR TYPE bool USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;

ALTER OPERATOR FAMILY brindle_integer_ops USING brindle ADD
    OPERATOR 1 < (int2, int4),
    OPERATOR 2 <= (int2, int4),
    OPERATOR 3 = (int2, int4),
    OPERATOR 4 >= (int2, int4),
    OPERATOR 5 > (int2, int4),
    OPERATOR 1 < (int2, int8),
    OPERATOR 2 <= (int2, int8),
    OPERATOR 3 = (int2, int8),
    OPERATOR 4 >= (int2, int8),
    OPERATOR 5 > (int2, int8),
    OPERATOR 1 < (int4, int2),
    OPERATOR 2 <= (int4, int2),
    OPERATOR 3 = (int4, int2),
    OPERATOR 4 >= (int4, int2),
    OPERATOR 5 > (int4, int2),
    OPERATOR 1 < (int4, int8),
    OPERATOR 2 <= (int4, int8),
    OPERATOR 3 = (int4, int8),
    OPERATOR 4 >= (int4, int8),
    OPERATOR 5 > (int4, int8),
    OPERATOR 1 < (int8, int2),
    OPERATOR 2 <= (int8, int2),
    OPERATOR 3 = (int8, int2),
    OPERATOR 4 >= (int8, int2),
    OPERATOR 5 > (int8, int2),
    OPERATOR 1 < (int8, int4),
    OPERATOR 2 <= (int8, int4),
    OPERATOR 3 = (int8, int4),
    OPERATOR 4 >= (int8, int4),
    OPERATOR 5 > (int8, int4);
ALTER OPERATOR FAMILY brindle_float_ops USING brindle ADD
    OPERATOR 1 < (float4, float8),
    OPERATOR 2 <= (float4, float8),
    OPERATOR 3 = (float4, float8),
    OPERATOR 4 >= (float4, float8),
    OPERATOR 5 > (float4, float8),
    OPERATOR 1 < (float8, float4),
    OPERATOR 2 <= (float8, float4),
    OPERATOR 3 = (float8, float4),
    OPERATOR 4 >= (float8, float4),
    OPERATOR 5 > (float8, float4);
"#,
    name = "brindle_attribute_opclasses",
    requires = [brindle_amhandler],
);

// Added in 0.3.0; `sql/brindle--0.2.1--0.3.0.sql` creates the same classes for a
// database that is being updated.
//
// One class each and no cross-type members. Comparing a `date` or a `timestamp`
// with a `timestamptz` depends on the session's time zone, and a date and a
// timestamp are stored in different units, so those pairs stay with the executor.
//
// Text, uuid and enum declare `=` alone, because what is stored for them has no
// order. The text class also serves `varchar` and domains over either, and
// `anyenum` every enum type.
extension_sql!(
    r#"
CREATE OPERATOR CLASS brindle_date_ops DEFAULT FOR TYPE date USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_timestamp_ops DEFAULT FOR TYPE timestamp USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_timestamptz_ops DEFAULT FOR TYPE timestamptz USING brindle AS
    OPERATOR 1 <, OPERATOR 2 <=, OPERATOR 3 =, OPERATOR 4 >=, OPERATOR 5 >;
CREATE OPERATOR CLASS brindle_text_ops DEFAULT FOR TYPE text USING brindle AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS brindle_uuid_ops DEFAULT FOR TYPE uuid USING brindle AS
    OPERATOR 3 =;
CREATE OPERATOR CLASS brindle_enum_ops DEFAULT FOR TYPE anyenum USING brindle AS
    OPERATOR 3 =;
"#,
    name = "brindle_attribute_opclasses_0_3_0",
    requires = [brindle_amhandler],
);

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use core::sync::atomic::{AtomicBool, Ordering};

    use pgrx::prelude::*;

    /// Makes every string and uuid hash alike. Nobody can write down two strings
    /// that collide under SipHash, and what happens then has to be tested.
    pub(super) static EVERY_HASH_COLLIDES: AtomicBool = AtomicBool::new(false);

    const ROWS: i32 = 600;

    /// A table with one column of every type added in 0.3.0. Rows 1 and 2 hold the
    /// largest and smallest value of each type that has them, every 13th row is NULL
    /// throughout, and row 3's label is long enough to be stored out of line.
    fn create_table(table: &str) {
        Spi::run(&format!(
            "DO $$ BEGIN
               IF to_regtype('attr_state') IS NULL THEN
                 CREATE TYPE attr_state AS ENUM ('queued', 'active', 'done');
                 ALTER TYPE attr_state ADD VALUE 'blocked' BEFORE 'active';
                 CREATE DOMAIN attr_label AS text;
               END IF;
             END $$;
             CREATE TABLE {table} (
                 id int, embedding real[], bucket int, day date, at timestamp,
                 at_tz timestamptz, label text, name varchar(40), kind attr_label,
                 tenant uuid, state attr_state);
             ALTER TABLE {table} ALTER label SET STORAGE EXTERNAL;"
        ))
        .expect("create");
    }

    /// Written by one `INSERT`: an `UPDATE` before the index is built would keep this
    /// transaction from using it (`pg_index.indcheckxmin`).
    fn insert_rows(table: &str, from: i32, to: i32) {
        Spi::run(&format!(
            "INSERT INTO {table}
             SELECT i, ARRAY(SELECT ((i * (2 * d + 3) + d * d * 7) % 1009)::real
                             FROM generate_series(0, 7) d ORDER BY d),
                    b, day, day + time '08:30' + i * interval '1 microsecond',
                    day::timestamp AT TIME ZONE 'UTC',
                    CASE i WHEN 1 THEN '' WHEN 2 THEN 'caf\u{e9}'
                           WHEN 3 THEN repeat('long ', 4000) ELSE 'label ' || b END,
                    'name ' || b, 'kind ' || b, md5(b::text)::uuid,
                    (enum_range(NULL::attr_state))[1 + b % 3]
             FROM (SELECT i, nullif(i % 13, 0) AS b,
                          CASE i WHEN 1 THEN 'infinity' WHEN 2 THEN '-infinity'
                                 ELSE date '1999-12-20' + nullif(i % 13, 0) END AS day
                   FROM generate_series({from}, {to}) i) v"
        ))
        .expect("insert");
    }

    /// Build the index over part of the rows and insert the rest through it.
    fn create_indexed(table: &str, column: &str) {
        create_table(table);
        insert_rows(table, 1, ROWS / 2);
        Spi::run(&format!(
            "CREATE INDEX {table}_idx ON {table} USING brindle (embedding, {column})"
        ))
        .expect("create index");
        insert_rows(table, ROWS / 2 + 1, ROWS);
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

    fn use_index(on: bool) {
        Spi::run(&format!(
            "SET LOCAL enable_seqscan = {}; SET LOCAL enable_indexscan = {on};
             SET LOCAL enable_bitmapscan = off",
            !on
        ))
        .expect("set");
    }

    /// Every `id` a filter returns, by index scan and by sequential scan, having
    /// checked that the index really was given the filter.
    fn both_ways(table: &str, filter: &str) -> (Vec<String>, Vec<String>) {
        let all = format!("SELECT id::text FROM {table} WHERE {filter}");
        let sorted = |sql: &str| {
            let mut ids = lines(sql);
            ids.sort();
            ids
        };
        use_index(true);
        let plan = lines(&format!("EXPLAIN (COSTS OFF) {all}")).join("\n");
        assert!(
            plan.contains(&format!("{table}_idx"))
                && plan.contains("Index Cond")
                && !plan.contains("Filter:"),
            "{filter} is not the index's to answer:\n{plan}"
        );
        let by_index = sorted(&all);
        use_index(false);
        (by_index, sorted(&all))
    }

    /// The nearest rows that pass `filter`, in order, through the index.
    fn nearest(table: &str, filter: &str, query: i32) -> Vec<String> {
        use_index(true);
        lines(&format!(
            "SELECT id::text FROM {table} WHERE {filter}
             ORDER BY embedding <-> ARRAY(SELECT ((d * 37 + {query} * 53) % 1009)::real
                                          FROM generate_series(1, 8) d) LIMIT 10"
        ))
    }

    fn check(table: &str, column: &str, filters: &[&str]) {
        create_indexed(table, column);
        for filter in filters {
            let (by_index, by_seqscan) = both_ways(table, filter);
            assert_eq!(by_index, by_seqscan, "{filter}");
            assert!(!by_seqscan.is_empty(), "{filter} tests nothing");
            for id in nearest(table, filter, 1) {
                assert!(by_seqscan.contains(&id), "{filter} returned row {id}");
            }
        }
    }

    #[pg_test]
    fn date_filters_agree_with_a_sequential_scan() {
        check(
            "t_day",
            "day",
            &[
                "day = '1999-12-25'",
                "day < '1999-12-25'",
                "day <= '2000-01-01'", // day zero, with negative ones before it
                "day >= '2000-01-01'",
                "day > '1999-12-25' AND day < '1999-12-30'",
                "day = 'infinity'",
                "day < 'infinity'",
                "day > '-infinity'",
                "day <= '-infinity'",
                "day >= '4713-01-01 BC'",
                "day <= '5874897-12-31'",
            ],
        );
    }

    #[pg_test]
    fn timestamp_filters_agree_with_a_sequential_scan() {
        check(
            "t_at",
            "at",
            &[
                "at = '1999-12-25 08:30:00.000005'",
                "at > '1999-12-25 08:30:00.000005'",
                "at <= '1999-12-25 08:30:00.000005'",
                "at BETWEEN '1999-12-25' AND '1999-12-28'",
                "at >= 'infinity'",
                "at < 'infinity'",
                "at = '-infinity'",
                "at >= '4713-01-01 BC'",
                "at <= '294276-12-31 23:59:59.999999'",
            ],
        );
    }

    #[pg_test]
    fn timestamptz_filters_agree_with_a_sequential_scan() {
        // The stored value is an instant, so the zone only changes how a literal
        // reads.
        for (table, zone) in [("t_tz_a", "Asia/Kolkata"), ("t_tz_b", "America/Winnipeg")] {
            Spi::run(&format!("SET LOCAL timezone = '{zone}'")).expect("set");
            check(
                table,
                "at_tz",
                &[
                    "at_tz = '1999-12-25 00:00+00'",
                    "at_tz >= '1999-12-25'",
                    "at_tz < '1999-12-25'",
                    "at_tz < now() - interval '1 day'",
                    "at_tz = 'infinity'",
                    "at_tz > '-infinity' AND at_tz < 'infinity'",
                    "at_tz = '-infinity'",
                ],
            );
        }
    }

    #[pg_test]
    fn text_filters_agree_with_a_sequential_scan() {
        check(
            "t_label",
            "label",
            &[
                "label = 'label 4'",
                "label = ''",
                "label = 'caf\u{e9}'",
                "label = repeat('long ', 4000)",
                "label = 'label 4'::varchar",
            ],
        );
        for none in ["label = 'Label 4'", "label = 'label 4 '", "label = 'label'"] {
            let (by_index, by_seqscan) = both_ways("t_label", none);
            assert_eq!((by_index.len(), by_seqscan.len()), (0, 0), "{none}");
        }
        // Types that reach the text class by being stored as text.
        check("t_name", "name", &["name = 'name 4'"]);
        check("t_kind", "kind", &["kind = 'kind 4'"]);
    }

    #[pg_test]
    fn uuid_and_enum_filters_agree_with_a_sequential_scan() {
        check(
            "t_tenant",
            "tenant",
            &["tenant = md5('4')::uuid", "tenant = md5('12')::uuid"],
        );
        check(
            "t_state",
            "state",
            &["state = 'queued'", "state = 'blocked'", "state = 'active'"],
        );
    }

    #[pg_test]
    fn several_new_types_filter_together() {
        create_indexed("t_many", "label, day, state, tenant");
        for filter in [
            "label = 'label 4' AND day >= '1999-12-24'",
            "label = 'label 4' AND state = 'blocked' AND tenant = md5('4')::uuid",
            "day < '2000-01-01' AND state = 'queued'",
        ] {
            let (by_index, by_seqscan) = both_ways("t_many", filter);
            assert_eq!(by_index, by_seqscan, "{filter}");
            assert!(!by_seqscan.is_empty(), "{filter} tests nothing");
        }
    }

    /// The same rows in the same order as the filter stored as an integer: hashing
    /// a label costs no recall.
    #[pg_test]
    fn a_label_finds_what_its_number_finds() {
        create_table("t_same");
        insert_rows("t_same", 1, ROWS);
        let answers = |column: &str, filter: &str| -> Vec<Vec<String>> {
            Spi::run(&format!(
                "DROP INDEX IF EXISTS t_same_idx;
                 CREATE INDEX t_same_idx ON t_same USING brindle (embedding, {column})"
            ))
            .expect("create index");
            both_ways("t_same", filter);
            (0..30).map(|q| nearest("t_same", filter, q)).collect()
        };
        let by_number = answers("bucket", "bucket = 7");
        assert!(by_number.iter().all(|ids| ids.len() == 10));
        assert_eq!(answers("label", "label = 'label 7'"), by_number);
        assert_eq!(answers("tenant", "tenant = md5('7')::uuid"), by_number);
    }

    #[pg_test]
    fn a_hash_collision_never_returns_a_wrong_row() {
        EVERY_HASH_COLLIDES.store(true, Ordering::Relaxed);
        check("t_hit_label", "label", &["label = 'label 4'", "label = ''"]);
        check("t_hit_tenant", "tenant", &["tenant = md5('4')::uuid"]);

        // The premise: the index did return rows with other labels, and the
        // executor is what removed them.
        use_index(true);
        let plan = lines(
            "EXPLAIN (ANALYZE, COSTS OFF, TIMING OFF, SUMMARY OFF)
             SELECT id FROM t_hit_label WHERE label = 'label 4'",
        )
        .join("\n");
        assert!(plan.contains("Rows Removed by Index Recheck"), "{plan}");
        EVERY_HASH_COLLIDES.store(false, Ordering::Relaxed);
    }

    /// What the index cannot compare stays with the executor, and is still right.
    #[pg_test]
    fn comparisons_the_index_cannot_make_are_filtered_afterwards() {
        create_indexed("t_left", "label, state, day, at_tz");
        for (filter, column) in [
            ("label < 'label 4'", "label"),
            ("label LIKE 'label 1%'", "label"),
            ("label = 'label 4' COLLATE \"C\"", "label"),
            ("state > 'queued'", "state"),
            ("day < timestamptz '1999-12-25'", "day"),
            ("at_tz >= date '1999-12-25'", "at_tz"),
        ] {
            let query = format!(
                "SELECT id::text FROM t_left WHERE {filter}
                 ORDER BY embedding <-> ARRAY[1,2,3,4,5,6,7,8]::real[] LIMIT 10"
            );
            use_index(true);
            let plan = lines(&format!("EXPLAIN (COSTS OFF) {query}")).join("\n");
            assert!(
                plan.contains("t_left_idx")
                    && plan.contains("Filter:")
                    && !plan.contains("Index Cond"),
                "{filter} on {column}:\n{plan}"
            );
            let found = lines(&query);
            assert!(!found.is_empty(), "{filter} tests nothing");
            use_index(false);
            let right = lines(&format!("SELECT id::text FROM t_left WHERE {filter}"));
            assert!(found.iter().all(|id| right.contains(id)), "{filter}");
        }
    }

    #[pg_test]
    #[should_panic(expected = "column 2 of the index has a nondeterministic collation")]
    fn a_collation_that_equates_different_bytes_is_refused() {
        Spi::run(
            "CREATE COLLATION attr_nocase
                 (provider = icu, locale = 'und-u-ks-level2', deterministic = false);
             CREATE TABLE t_nocase (label text COLLATE attr_nocase, embedding real[]);
             CREATE INDEX ON t_nocase USING brindle (embedding, label)",
        )
        .expect("create index");
    }

    /// A type like `citext`, which ships with Postgres but not with every
    /// installation: stored as text, with an implicit cast to it and its own `=`.
    fn create_text_like_type() {
        Spi::run(
            "CREATE TYPE attr_texty;
             CREATE FUNCTION attr_texty_in(cstring) RETURNS attr_texty
                 AS 'textin' LANGUAGE internal IMMUTABLE STRICT;
             CREATE FUNCTION attr_texty_out(attr_texty) RETURNS cstring
                 AS 'textout' LANGUAGE internal IMMUTABLE STRICT;
             CREATE TYPE attr_texty (INPUT = attr_texty_in, OUTPUT = attr_texty_out,
                                     LIKE = text, COLLATABLE = true);
             CREATE CAST (attr_texty AS text) WITHOUT FUNCTION AS IMPLICIT;
             CREATE TABLE t_texty (id int, label attr_texty, embedding real[]);
             INSERT INTO t_texty SELECT i, ('label ' || i % 10)::attr_texty,
                                        ARRAY[i, 1]::real[] FROM generate_series(1, 1000) i;",
        )
        .expect("create type");
    }

    #[pg_test]
    #[should_panic(expected = "attr_texty, which has its own comparisons")]
    fn a_type_with_its_own_equality_is_refused() {
        create_text_like_type();
        Spi::run("CREATE INDEX ON t_texty USING brindle (embedding, label)").expect("create index");
    }

    /// The way out that error suggests.
    #[pg_test]
    fn an_expression_can_be_filtered_on() {
        create_text_like_type();
        Spi::run("CREATE INDEX t_texty_idx ON t_texty USING brindle (embedding, (label::text))")
            .expect("create index");
        let (by_index, by_seqscan) = both_ways("t_texty", "label::text = 'label 4'");
        assert_eq!(by_index, by_seqscan);
        assert_eq!(by_index.len(), 100);
    }

    /// The way out the collation error suggests.
    #[pg_test]
    fn a_deterministic_collation_in_the_index_is_enough() {
        Spi::run(
            "CREATE COLLATION attr_nocase
                 (provider = icu, locale = 'und-u-ks-level2', deterministic = false);
             CREATE TABLE t_c (id int, label text COLLATE attr_nocase, embedding real[]);
             INSERT INTO t_c SELECT i, CASE WHEN i % 2 = 0 THEN 'Active' ELSE 'active' END,
                                    ARRAY[i, 1]::real[] FROM generate_series(1, 1000) i;
             CREATE INDEX t_c_idx ON t_c USING brindle (embedding, label COLLATE \"C\")",
        )
        .expect("create index");
        let (by_index, by_seqscan) = both_ways("t_c", "label = 'active' COLLATE \"C\"");
        assert_eq!(by_index, by_seqscan);
        assert_eq!(by_index.len(), 500);

        // The column's own `=` matches both spellings, so the index must not be
        // given that one.
        use_index(true);
        let found = lines(
            "SELECT DISTINCT label COLLATE \"C\" FROM
                 (SELECT label FROM t_c WHERE label = 'active'
                  ORDER BY embedding <-> ARRAY[1,1]::real[] LIMIT 10) s",
        );
        assert_eq!(found.len(), 2);
    }
}
