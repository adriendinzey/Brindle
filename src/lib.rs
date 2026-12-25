//! Brindle — filter-aware, hybrid vector search for PostgreSQL.
//!
//! The SQL surface:
//!
//! - the `brindle_vector` type ([`pg_vector`]) and distance functions over it
//!   and over `real[]`;
//! - the `brindle` index access method ([`index_am`]), which stores an HNSW
//!   graph in Postgres pages, answers `ORDER BY embedding <-> $1 LIMIT k` from
//!   it with `WHERE` predicates on indexed attribute columns pushed into the
//!   traversal, and stays current through WAL-logged inserts and `VACUUM`;
//! - `brindle_hybrid()` ([`hybrid`]), which fuses a vector search with
//!   Postgres full-text search via Reciprocal Rank Fusion.
//!
//! What is built and what is not is tracked in `docs/ROADMAP.md`.
//!
//! Layering: all algorithmic logic lives in the Postgres-free [`brindle_core`]
//! crate (e.g. [`brindle_core::distance`], [`brindle_core::hnsw`]); this crate
//! is the thin pgrx boundary that adapts Postgres types and turns
//! `Result::Err` into a Postgres `ERROR`.

use brindle_core::distance;
use pgrx::prelude::*;

pub mod guc;
pub mod hybrid;
pub mod index_am;
pub mod pg_vector;

::pgrx::pg_module_magic!();

/// Library load hook. Postgres calls this once per backend, before any SQL
/// function or index callback in this extension can run, which is the only
/// point at which custom GUCs and reloptions may be registered.
#[pg_guard]
pub extern "C-unwind" fn _PG_init() {
    guc::init();
    index_am::options::init();
}

/// Adapt a kernel `Result` into a Postgres value, raising a clean `ERROR` on
/// failure instead of panicking. Keeps `unwrap()` out of the SQL-facing path.
#[inline]
pub(crate) fn or_error(result: Result<f32, distance::DistanceError>) -> f32 {
    result.unwrap_or_else(|e| error!("brindle: {e}"))
}

/// Euclidean (L2) distance between two `real[]` vectors.
#[pg_extern(immutable, strict, parallel_safe)]
fn brindle_l2_distance(a: Vec<f32>, b: Vec<f32>) -> f32 {
    or_error(distance::l2_distance(&a, &b))
}

/// Squared Euclidean distance between two `real[]` vectors: the same ordering
/// as [`brindle_l2_distance`] without the square root, which is how the index
/// ranks internally.
#[pg_extern(immutable, strict, parallel_safe)]
fn brindle_l2_squared_distance(a: Vec<f32>, b: Vec<f32>) -> f32 {
    or_error(distance::l2_squared(&a, &b))
}

/// Cosine distance (`1 - cosine_similarity`) between two `real[]` vectors.
#[pg_extern(immutable, strict, parallel_safe)]
fn brindle_cosine_distance(a: Vec<f32>, b: Vec<f32>) -> f32 {
    or_error(distance::cosine_distance(&a, &b))
}

/// Inner product (raw dot product) between two `real[]` vectors.
#[pg_extern(immutable, strict, parallel_safe)]
fn brindle_inner_product(a: Vec<f32>, b: Vec<f32>) -> f32 {
    or_error(distance::inner_product(&a, &b))
}

/// Negative inner product (`<#>` semantics: smaller is nearer).
#[pg_extern(immutable, strict, parallel_safe)]
fn brindle_negative_inner_product(a: Vec<f32>, b: Vec<f32>) -> f32 {
    or_error(distance::negative_inner_product(&a, &b))
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn l2_distance_via_spi() {
        let d = Spi::get_one::<f32>(
            "SELECT brindle_l2_distance(ARRAY[1,2,3]::real[], ARRAY[4,5,6]::real[])",
        )
        .expect("SPI failed")
        .expect("null result");
        assert!((d - 5.196_152).abs() < 1e-4, "got {d}");
    }

    /// The squares of these leave the range of `real`; the distances do not.
    #[pg_test]
    fn l2_distance_of_extreme_vectors_via_spi() {
        for (operands, want) in [
            ("ARRAY[3e25, 4e25]::real[], ARRAY[0, 0]::real[]", 5e25f32),
            ("ARRAY[3e-30, 4e-30]::real[], ARRAY[0, 0]::real[]", 5e-30),
        ] {
            let d = Spi::get_one::<f32>(&format!("SELECT brindle_l2_distance({operands})"))
                .expect("SPI failed")
                .expect("null result");
            assert!((d / want - 1.0).abs() < 1e-6, "got {d:e}, want {want:e}");
        }
        let nearer = Spi::get_one::<bool>(
            "SELECT '[1e25,0]'::brindle_vector <-> '[0,0]' < '[2e25,0]'::brindle_vector <-> '[0,0]'",
        )
        .expect("SPI failed")
        .expect("null result");
        assert!(nearer, "the operator must tell two far vectors apart");
    }

    #[pg_test]
    fn l2_squared_distance_via_spi() {
        let d = Spi::get_one::<f32>(
            "SELECT brindle_l2_squared_distance(ARRAY[1,2,3]::real[], ARRAY[4,5,6]::real[])",
        )
        .expect("SPI failed")
        .expect("null result");
        assert!((d - 27.0).abs() < 1e-4, "got {d}");
    }

    #[pg_test]
    fn cosine_distance_via_spi() {
        let d = Spi::get_one::<f32>(
            "SELECT brindle_cosine_distance(ARRAY[1,0]::real[], ARRAY[0,1]::real[])",
        )
        .expect("SPI failed")
        .expect("null result");
        assert!((d - 1.0).abs() < 1e-4, "got {d}");
    }

    #[pg_test]
    fn inner_product_via_spi() {
        let d = Spi::get_one::<f32>(
            "SELECT brindle_inner_product(ARRAY[1,2,3]::real[], ARRAY[4,5,6]::real[])",
        )
        .expect("SPI failed")
        .expect("null result");
        assert!((d - 32.0).abs() < 1e-4, "got {d}");
    }

    #[pg_test(error = "brindle: vector dimension mismatch: 2 != 1")]
    fn dimension_mismatch_raises_error() {
        Spi::get_one::<f32>("SELECT brindle_l2_distance(ARRAY[1,2]::real[], ARRAY[1]::real[])")
            .expect("SPI failed");
    }
}

/// pgrx test harness configuration (used by `cargo pgrx test`).
#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {}

    pub fn postgresql_conf_options() -> Vec<&'static str> {
        vec![]
    }
}
