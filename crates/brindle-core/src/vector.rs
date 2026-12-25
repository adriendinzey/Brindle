//! Metric selection and vector validation — the bridge from the pure distance
//! kernels ([`crate::distance`]) to the index. No Postgres dependencies, so this
//! is unit-testable with plain `cargo test`.
//!
//! Every metric is normalized so that **smaller is nearer**, which lets the HNSW
//! candidate heaps treat the value uniformly regardless of metric.

use std::cmp::Ordering;

use crate::distance::{self, DistanceError};

/// Order two distances, nearest first. `NaN` means the distance is undefined (a
/// zero vector has none under cosine), so it comes after every number, infinity
/// included, whichever sign it carries. PostgreSQL sorts floats the same way.
#[inline]
pub(crate) fn cmp_distance(a: f32, b: f32) -> Ordering {
    // One NaN for all of them, positive, which `total_cmp` puts after infinity.
    // Every step of every heap compares, and this is cheaper than comparing twice.
    let one_nan = |d: f32| if d.is_nan() { f32::NAN } else { d };
    one_nan(a).total_cmp(&one_nan(b))
}

/// Whether distance `a` is strictly nearer than `b`, with `NaN` farthest of all.
///
/// Use this and not `a < b`, which is false whenever either side is `NaN`: a
/// single `NaN` among the results a search holds would then keep out everything
/// nearer. For two numbers it is exactly `a < b`.
#[inline]
pub(crate) fn is_nearer(a: f32, b: f32) -> bool {
    a < b || (b.is_nan() && !a.is_nan())
}

/// Distance metric an index is built/queried with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    /// Euclidean distance. Internally uses **squared** L2 (monotonic with true L2
    /// but cheaper — no `sqrt`). Take the square root yourself only if you need a
    /// real distance magnitude; ordering is identical, up to the ties at the ends
    /// of the `f32` range that [`distance::l2_squared`] describes.
    L2,
    /// Cosine distance, `1 - cosine_similarity`, in `[0, 2]`.
    Cosine,
    /// Negative inner product, so larger similarity ⇒ smaller value ("nearer").
    InnerProduct,
}

impl Metric {
    /// Distance between two equal-length vectors under this metric. Smaller is
    /// always nearer. Propagates [`DistanceError`] on a dimension mismatch.
    #[inline]
    pub fn distance(self, a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
        match self {
            Metric::L2 => distance::l2_squared(a, b),
            Metric::Cosine => distance::cosine_distance(a, b),
            Metric::InnerProduct => distance::negative_inner_product(a, b),
        }
    }

    /// Whether `v` has a distance to anything under this metric. A zero vector has
    /// no direction, so under cosine it has none, and nothing can rank it.
    ///
    /// Keep such a vector out of a graph. [`Hnsw`](crate::hnsw::Hnsw) accepts one
    /// and ranks it last, but its edges lead nowhere in particular: enough of them
    /// together wall off part of the graph. An empty vector passes: it is not a
    /// vector at all, and the graph refuses it with an error of its own.
    #[inline]
    pub fn can_rank(self, v: &[f32]) -> bool {
        self != Metric::Cosine || v.is_empty() || v.iter().any(|&x| x != 0.0)
    }

    /// Stable on-disk discriminant for serialized indexes. Existing codes must
    /// never be renumbered — persisted graphs decode through them.
    pub fn code(self) -> u8 {
        match self {
            Metric::L2 => 0,
            Metric::Cosine => 1,
            Metric::InnerProduct => 2,
        }
    }

    /// Inverse of [`Metric::code`]; `None` for an unknown discriminant.
    pub fn from_code(code: u8) -> Option<Metric> {
        match code {
            0 => Some(Metric::L2),
            1 => Some(Metric::Cosine),
            2 => Some(Metric::InnerProduct),
            _ => None,
        }
    }
}

/// Validate that `v` matches the expected dimensionality.
#[inline]
pub fn validate_dim(v: &[f32], expected: usize) -> Result<(), DistanceError> {
    if v.len() != expected {
        return Err(DistanceError::DimensionMismatch {
            left: expected,
            right: v.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    #[test]
    fn nan_is_farther_than_everything() {
        let nans = [f32::NAN, -f32::NAN];
        for x in [f32::NEG_INFINITY, -1.0, 0.0, 1.0, f32::INFINITY] {
            for nan in nans {
                assert!(is_nearer(x, nan) && !is_nearer(nan, x));
                assert_eq!(cmp_distance(x, nan), Ordering::Less);
                assert_eq!(cmp_distance(nan, x), Ordering::Greater);
            }
        }
        for a in nans {
            for b in nans {
                assert!(!is_nearer(a, b));
                assert_eq!(cmp_distance(a, b), Ordering::Equal);
            }
        }
        assert!(is_nearer(1.0, 2.0) && !is_nearer(2.0, 1.0) && !is_nearer(1.0, 1.0));
        // Equal as numbers, though a total order tells them apart.
        assert!(!is_nearer(-0.0, 0.0));
    }

    #[test]
    fn only_a_zero_vector_under_cosine_cannot_be_ranked() {
        let zero = [0.0f32, -0.0, 0.0];
        let tiny = [0.0f32, 1e-45, 0.0];
        for metric in [Metric::L2, Metric::InnerProduct, Metric::Cosine] {
            assert_eq!(metric.can_rank(&zero), metric != Metric::Cosine);
            assert!(metric.can_rank(&tiny));
            // It says no exactly when the kernel has no answer.
            for v in [&zero, &tiny] {
                let d = metric.distance(v, &[1.0, 2.0, 3.0]).unwrap();
                assert_eq!(metric.can_rank(v), !d.is_nan(), "{metric:?} {v:?}: {d}");
            }
        }
    }

    #[test]
    fn l2_uses_squared_distance() {
        // squared L2 of [1,2,3] vs [4,5,6] = 9+9+9 = 27 (no sqrt)
        let d = Metric::L2
            .distance(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0])
            .unwrap();
        assert!((d - 27.0).abs() < EPS, "got {d}");
    }

    #[test]
    fn cosine_orthogonal_is_one() {
        let d = Metric::Cosine.distance(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
        assert!((d - 1.0).abs() < EPS, "got {d}");
    }

    #[test]
    fn inner_product_smaller_is_nearer() {
        // identical vectors (largest dot) must be "nearer" than orthogonal ones
        let near = Metric::InnerProduct
            .distance(&[1.0, 1.0], &[1.0, 1.0])
            .unwrap(); // -2
        let far = Metric::InnerProduct
            .distance(&[1.0, 1.0], &[0.0, 0.0])
            .unwrap(); //  0
        assert!(near < far, "near={near} should be < far={far}");
    }

    #[test]
    fn dimension_mismatch_is_error_not_panic() {
        assert!(Metric::L2.distance(&[1.0, 2.0], &[1.0]).is_err());
        assert!(validate_dim(&[1.0, 2.0], 3).is_err());
        assert!(validate_dim(&[1.0, 2.0], 2).is_ok());
    }
}
