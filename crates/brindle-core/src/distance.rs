//! Distance kernels.
//!
//! These are **pure Rust over `&[f32]` slices** with no Postgres dependency, so
//! they can be unit-tested with `cargo test` and benchmarked in isolation. The
//! `brindle` extension crate wraps them and converts errors into Postgres
//! `ERROR`s at the boundary.
//!
//! The hot path never allocates, and it is written so the compiler can vectorize
//! it. A plain `sum += x * y` loop is not: floating-point addition does not
//! associate, so the compiler must add in the order written, one term at a time.
//! [`sum_chunks`] fixes a parallel order in the source instead. The result is the
//! same on every machine, whatever vector width it has. Explicit SIMD
//! (`std::arch`) would buy wider registers and is not used yet.

use std::fmt;

/// Error returned by distance kernels for malformed input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistanceError {
    /// Operands have different dimensionality.
    DimensionMismatch { left: usize, right: usize },
}

impl fmt::Display for DistanceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DistanceError::DimensionMismatch { left, right } => {
                write!(f, "vector dimension mismatch: {left} != {right}")
            }
        }
    }
}

impl std::error::Error for DistanceError {}

#[inline]
fn check_dims(a: &[f32], b: &[f32]) -> Result<(), DistanceError> {
    if a.len() != b.len() {
        return Err(DistanceError::DimensionMismatch {
            left: a.len(),
            right: b.len(),
        });
    }
    Ok(())
}

/// Running totals kept side by side in [`sum_chunks`]. Sixteen fills four 128-bit
/// registers, enough for the additions to overlap instead of waiting on each
/// other, and two 256-bit ones, so a wider target would add in the same order.
const LANES: usize = 16;

/// Sum `term` over the pairs in two equally long runs of whole chunks. Each
/// position in a chunk has its own total, and those are added together at the
/// end.
#[inline(always)]
fn sum_chunks(a: &[[f32; LANES]], b: &[[f32; LANES]], term: impl Fn(f32, f32) -> f32) -> f32 {
    if a.is_empty() {
        return 0.0;
    }
    let mut lanes = [0.0f32; LANES];
    for (x, y) in a.iter().zip(b) {
        for i in 0..LANES {
            lanes[i] += term(x[i], y[i]);
        }
    }
    // Halve the lanes until one is left, so this vectorizes too.
    let mut width = LANES;
    while width > 1 {
        width /= 2;
        for i in 0..width {
            lanes[i] += lanes[i + width];
        }
    }
    lanes[0]
}

/// Sum `term` over the pairs of `a` and `b`: whole chunks through
/// [`sum_chunks`], then what is left in order. Assumes equal length (callers
/// check).
#[inline(always)]
fn sum_pairs(a: &[f32], b: &[f32], term: impl Fn(f32, f32) -> f32) -> f32 {
    let (a_chunks, a_rest) = a.as_chunks();
    let (b_chunks, b_rest) = b.as_chunks();
    let mut sum = sum_chunks(a_chunks, b_chunks, &term);
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        sum += term(x, y);
    }
    sum
}

/// Dot product. Assumes equal length (callers check). Allocation-free.
///
/// The sum is `f32`, so large components can overflow it even when the true
/// value would fit; [`inner_product`] handles that.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    sum_pairs(a, b, |x, y| x * y)
}

/// Below this, a squared length summed in `f32` may be mostly rounding error
/// from subnormal terms, so the pass is redone in `f64`. Each subnormal term is
/// off by at most 2⁻¹⁵⁰, so above this bound they add at most about 1e-11
/// relative error even at 16 000 dimensions — far less than the ordinary `f32`
/// rounding of the sum itself.
const MIN_TRUSTED_F32_NORM: f32 = 1e-30;

/// Squared Euclidean (L2²) distance. Avoids the `sqrt` for ranking, where
/// monotonicity is all that matters.
///
/// The sum itself neither overflows nor loses small terms, so the only limit is
/// the range of the `f32` returned: a square past `f32::MAX` (vectors more than
/// about 1.8e19 apart) is infinity, and one below the smallest `f32` (less than
/// about 3e-23 apart) is 0. Pairs that far out tie; [`l2_distance`] still tells
/// them apart.
#[inline]
pub fn l2_squared(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    Ok(l2_squared_wide(a, b)? as f32)
}

/// Euclidean (L2) distance.
///
/// Right for any finite components, however large or small: the square is held
/// in `f64` until its root is taken, so only a distance that is itself past
/// `f32::MAX` comes back as infinity.
///
/// Never orders two pairs the other way round from [`l2_squared`], which is what
/// an index ranks by, though it can separate two that tie there.
#[inline]
pub fn l2_distance(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    let wide = l2_squared_wide(a, b)?;
    let squared = wide as f32;
    // Wherever the square keeps full precision, the root is taken of that very
    // number: from `wide` instead, two pairs that tie there could round apart.
    Ok(if squared.is_normal() {
        squared.sqrt()
    } else {
        wide.sqrt() as f32
    })
}

/// The squared distance, summed in `f32` when that can be trusted and redone in
/// `f64` when not: when it overflowed, or is small enough that terms may have
/// been lost on the way.
#[inline(always)]
fn l2_squared_wide(a: &[f32], b: &[f32]) -> Result<f64, DistanceError> {
    check_dims(a, b)?;
    let sum = sum_pairs(a, b, |x, y| {
        let d = x - y;
        d * d
    });
    if sum.is_finite() && sum >= MIN_TRUSTED_F32_NORM {
        return Ok(f64::from(sum));
    }
    Ok(l2_squared_f64(a, b, sum))
}

/// The same sum accumulated in `f64`. Slow path for [`l2_squared_wide`], which
/// passes on the `f32` sum it could not trust.
#[cold]
#[inline(never)]
fn l2_squared_f64(a: &[f32], b: &[f32], sum: f32) -> f64 {
    // Equal vectors land here too, and duplicates are common in real tables, so
    // settle them without the `f64` pass. `x - y` is 0 only when they are equal,
    // however small they are; OR-ing the bits without the sign vectorizes.
    if sum == 0.0 {
        let differing = a
            .iter()
            .zip(b)
            .fold(0u32, |acc, (x, y)| acc | ((x - y).to_bits() << 1));
        if differing == 0 {
            return 0.0;
        }
    }
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let d = f64::from(x) - f64::from(y);
            d * d
        })
        .sum()
}

/// Cosine *distance* = `1 - cosine_similarity`, in `[0, 2]`.
///
/// If either operand has zero magnitude the result is `NaN` (cosine is
/// undefined there), matching pgvector's behavior rather than erroring on
/// legitimately-stored zero vectors.
///
/// Nothing overflows or underflows for any finite `f32` component, from the
/// smallest subnormal to `f32::MAX`. The usual case is three `f32` sums combined
/// in `f64`: the product of the two squared lengths alone overflows `f32` for
/// components above about 4e8 (at 128 dimensions) and loses precision below
/// about 1e-11. When a sum itself overflows `f32` or is too small to trust, all
/// three are redone in `f64`; that costs several times as much and only happens
/// for such extreme vectors. As in pgvector, the similarity is clamped to
/// `[-1, 1]`, so rounding cannot take the distance outside `[0, 2]`.
#[inline]
pub fn cosine_distance(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    check_dims(a, b)?;
    // Three passes over the chunks, not one: the compiler vectorizes each of
    // these, and none of the ways tried of taking all three sums in one loop.
    // The remainder is scalar either way, so there one loop is cheaper.
    let (a_chunks, a_rest) = a.as_chunks();
    let (b_chunks, b_rest) = b.as_chunks();
    let product = |x: f32, y: f32| x * y;
    let mut ab = sum_chunks(a_chunks, b_chunks, product);
    let mut norm_a = sum_chunks(a_chunks, a_chunks, product);
    let mut norm_b = sum_chunks(b_chunks, b_chunks, product);
    for (&x, &y) in a_rest.iter().zip(b_rest) {
        ab += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if !(ab.is_finite()
        && norm_a.is_finite()
        && norm_b.is_finite()
        && norm_a >= MIN_TRUSTED_F32_NORM
        && norm_b >= MIN_TRUSTED_F32_NORM)
    {
        // A zero vector is stored legitimately and has no direction; answer it
        // without paying for the f64 pass. A zero squared length alone is not
        // enough, since tiny components square to zero in f32. OR-ing the bits
        // without the sign (so -0.0 counts) vectorizes; an early exit does not.
        let is_zero = |v: &[f32]| v.iter().fold(0u32, |acc, x| acc | (x.to_bits() << 1)) == 0;
        if (norm_a == 0.0 && is_zero(a)) || (norm_b == 0.0 && is_zero(b)) {
            return Ok(f32::NAN);
        }
        return Ok(cosine_distance_f64(a, b));
    }
    // Both squared lengths are f32 values, so their f64 product is exact.
    let denom = (f64::from(norm_a) * f64::from(norm_b)).sqrt();
    Ok(distance_from_similarity(f64::from(ab) / denom))
}

/// The same computation accumulated in `f64`, which holds the squares and
/// products of every finite `f32` without overflow or underflow. Slow path for
/// [`cosine_distance`]; callers have already checked the dimensions.
#[cold]
#[inline(never)]
fn cosine_distance_f64(a: &[f32], b: &[f32]) -> f32 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom == 0.0 {
        return f32::NAN;
    }
    distance_from_similarity(dot / denom)
}

/// `1 - similarity`, with the similarity clamped to `[-1, 1]` first: rounding
/// can push it just past either end, which would give a distance slightly
/// below 0 or above 2. `NaN` passes through.
#[inline]
fn distance_from_similarity(similarity: f64) -> f32 {
    (1.0 - similarity.clamp(-1.0, 1.0)) as f32
}

/// Inner product (raw dot). Larger means more similar.
///
/// For finite components this is never `NaN`. Totals of opposite sign can each
/// overflow `f32` and cancel to `NaN` when added, which would lose the row in a
/// ranking, so a sum that is not finite is redone in `f64`. Only a result that
/// is itself out of `f32` range comes back as an infinity.
#[inline]
pub fn inner_product(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    check_dims(a, b)?;
    let sum = dot(a, b);
    if sum.is_finite() {
        Ok(sum)
    } else {
        Ok(dot_f64(a, b) as f32)
    }
}

/// The dot product accumulated in `f64`, which holds every product of two finite
/// `f32`s and any sum of them this crate can index. Slow path for
/// [`inner_product`].
#[cold]
#[inline(never)]
fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

/// Negative inner product — pgvector's `<#>` operator semantics, so that
/// "smaller is nearer" holds uniformly across distance functions.
#[inline]
pub fn negative_inner_product(a: &[f32], b: &[f32]) -> Result<f32, DistanceError> {
    Ok(-inner_product(a, b)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f32 = 1e-5;

    /// Every length from empty to past three full chunks, so each possible
    /// remainder is covered, against a sum in `f64` — wide enough to be exact
    /// here for comparison purposes.
    #[test]
    fn kernels_match_an_f64_reference_at_every_length() {
        let component = |i: usize, k: f32| (i as f32 * k).sin() * 3.0;
        for len in 0..=3 * LANES + 1 {
            // Offsets keep either vector from being all zeros, where cosine is NaN.
            let a: Vec<f32> = (0..len).map(|i| component(i + 1, 0.37)).collect();
            let b: Vec<f32> = (0..len).map(|i| component(i + 5, 0.71)).collect();
            let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
                a.iter()
                    .zip(&b)
                    .map(|(&x, &y)| f(f64::from(x), f64::from(y)))
                    .sum()
            };
            let close = |got: f32, want: f64, what: &str| {
                assert!(
                    (f64::from(got) - want).abs() <= 1e-5 * want.abs().max(1.0),
                    "{what} at {len} components: got {got}, want {want}"
                );
            };
            close(dot(&a, &b), sum(&|x, y| x * y), "dot");
            close(
                l2_squared(&a, &b).unwrap(),
                sum(&|x, y| (x - y) * (x - y)),
                "l2_squared",
            );
            if len > 0 {
                let similarity =
                    sum(&|x, y| x * y) / (sum(&|x, _| x * x) * sum(&|_, y| y * y)).sqrt();
                close(cosine_distance(&a, &b).unwrap(), 1.0 - similarity, "cosine");
            }
        }
    }

    /// Building a graph takes the distance between two nodes from whichever end
    /// it is working on, so the answer must not depend on which: exactly, not
    /// just closely.
    #[test]
    fn inner_product_of_finite_vectors_is_never_nan() {
        // Every product is finite in `f32`, but lanes of opposite sign overflow
        // to opposite infinities.
        for len in [32usize, 40] {
            let a = vec![1.5e19f32; len];
            let b: Vec<f32> = (0..len)
                .map(|i| if i % 2 == 0 { 1.5e19 } else { -1.5e19 })
                .collect();
            assert!(dot(&a, &b).is_nan(), "the case this guards against");
            assert_eq!(inner_product(&a, &b), Ok(0.0));
            assert_eq!(negative_inner_product(&a, &b), Ok(0.0));
            // Out of range is an infinity of the right sign, which still ranks.
            assert_eq!(inner_product(&a, &a), Ok(f32::INFINITY));
        }
    }

    #[test]
    fn kernels_are_exactly_symmetric() {
        let a: Vec<f32> = (0..53).map(|i| (i as f32 * 0.37).sin()).collect();
        let b: Vec<f32> = (0..53).map(|i| (i as f32 * 0.71).cos()).collect();
        assert_eq!(dot(&a, &b), dot(&b, &a));
        assert_eq!(l2_squared(&a, &b), l2_squared(&b, &a));
        assert_eq!(cosine_distance(&a, &b), cosine_distance(&b, &a));
    }

    #[test]
    fn l2_known_value() {
        // sqrt(3^2 + 3^2 + 3^2) = sqrt(27) = 5.196152...
        let d = l2_distance(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
        assert!((d - 5.196_152).abs() < EPS, "got {d}");
    }

    #[test]
    fn l2_squared_skips_sqrt() {
        let d = l2_squared(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap();
        assert!((d - 27.0).abs() < EPS, "got {d}");
    }

    #[test]
    fn l2_is_right_at_any_magnitude() {
        // `[3c, 4c, 3c, 4c, …]` is `5c·√(pairs)` from the origin. The squares
        // overflow `f32` from about 1e19 and vanish below about 1e-23, long
        // before the distance itself does either.
        for len in [2usize, 8, 32, 53, 128] {
            for c in [
                1e-44f32, 1e-38, 1e-30, 1e-25, 3e-25, 1e-22, 1e-19, 1e-15, 1e-3, 1.0, 1e9, 1e18,
                1e19, 1e20, 3e20, 1e30, 1e36,
            ] {
                let v: Vec<f32> = (0..len)
                    .map(|i| if i % 2 == 0 { 3.0 * c } else { -4.0 * c })
                    .collect();
                let origin = vec![0.0f32; len];
                let want = v
                    .iter()
                    .map(|&x| f64::from(x) * f64::from(x))
                    .sum::<f64>()
                    .sqrt();
                for d in [l2_distance(&v, &origin), l2_distance(&origin, &v)] {
                    let got = f64::from(d.unwrap());
                    // One unit in the last place is all a subnormal can promise.
                    let slack = (want * 1e-6).max(f64::from(TINIEST));
                    assert!(
                        (got - want).abs() <= slack,
                        "component {c:e}, {len} of them: got {got:e}, want {want:e}"
                    );
                }
            }
        }
    }

    #[test]
    fn l2_squared_saturates_instead_of_losing_its_place() {
        // The index ranks on the square. Past `f32` it is infinity: behind every
        // distance that fits, and never NaN.
        let origin = [0.0f32; 40];
        assert_eq!(l2_squared(&[1e20; 40], &origin), Ok(f32::INFINITY));
        assert_eq!(
            l2_squared(&[f32::MAX; 40], &[f32::MIN; 40]),
            Ok(f32::INFINITY)
        );
        assert_eq!(
            l2_distance(&[f32::MAX; 40], &[f32::MIN; 40]),
            Ok(f32::INFINITY)
        );
        // Lanes that overflow one at a time are not enough to overflow the rest.
        let mut one_far = [1.0f32; 40];
        one_far[7] = 1e20;
        assert_eq!(l2_squared(&one_far, &origin), Ok(f32::INFINITY));

        // Small squares are subnormal, or gone, one by one; their sum is not.
        let small = [1e-22f32; 1000];
        let got = f64::from(l2_squared(&small, &[0.0; 1000]).unwrap());
        let want = 1000.0 * f64::from(1e-22f32).powi(2);
        assert!(
            (got - want).abs() <= want * 1e-3,
            "got {got:e}, want {want:e}"
        );
    }

    #[test]
    fn l2_between_equal_vectors_is_exactly_zero() {
        for c in [0.0f32, TINIEST, 1e-30, 1.0, f32::MAX] {
            assert_eq!(l2_squared(&[c; 53], &[c; 53]), Ok(0.0));
            assert_eq!(l2_distance(&[c; 53], &[c; 53]), Ok(0.0));
        }
        assert_eq!(l2_distance(&[0.0; 20], &[-0.0; 20]), Ok(0.0));
        // Opposite, not equal, though they differ only in sign.
        let d = l2_distance(&[1e-30; 20], &[-1e-30; 20]).unwrap();
        assert!(d > 8.9e-30 && d < 9.0e-30, "got {d:e}");
    }

    #[test]
    fn distance_to_self_is_zero() {
        let v = [0.3, -1.2, 4.0, 9.5];
        assert!(l2_distance(&v, &v).unwrap().abs() < EPS);
        assert!(cosine_distance(&v, &v).unwrap().abs() < EPS);
    }

    #[test]
    fn cosine_orthogonal_is_one() {
        let d = cosine_distance(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
        assert!((d - 1.0).abs() < EPS, "got {d}");
    }

    #[test]
    fn cosine_opposite_is_two() {
        let d = cosine_distance(&[1.0, 0.0], &[-1.0, 0.0]).unwrap();
        assert!((d - 2.0).abs() < EPS, "got {d}");
    }

    #[test]
    fn cosine_zero_vector_is_nan() {
        let d = cosine_distance(&[0.0, 0.0], &[1.0, 2.0]).unwrap();
        assert!(d.is_nan());
        let d = cosine_distance(&[1.0, 2.0], &[0.0, 0.0]).unwrap();
        assert!(d.is_nan());
        let d = cosine_distance(&[0.0; 128], &[0.0; 128]).unwrap();
        assert!(d.is_nan());
        let d = cosine_distance(&[-0.0, 0.0], &[1.0, 2.0]).unwrap();
        assert!(d.is_nan());
    }

    /// The smallest positive `f32` (a subnormal).
    const TINIEST: f32 = 1.0e-45;

    #[test]
    fn cosine_of_a_vector_with_itself_is_zero_at_any_magnitude() {
        // Every component the same: the vector's length is `c·√128`. Cosine
        // does not depend on length, so each of these must give 0. From 1e-19
        // to 1e-11 the product of the two squared lengths once underflowed, and
        // from 4e8 to 1e18 it overflowed. Further out the squared lengths
        // themselves underflow (1e-38 and below, where a nonzero vector has a
        // zero f32 squared length) or overflow (1e19 and above).
        for c in [
            TINIEST,
            1e-38,
            1e-19,
            1e-12,
            1e-11,
            1e-3,
            1.0,
            3e8,
            4e8,
            1e9,
            1e18,
            1e19,
            1e30,
            f32::MAX,
        ] {
            let v = [c; 128];
            let d = cosine_distance(&v, &v).unwrap();
            assert!(d.abs() < EPS, "component {c:e}: got {d}");
            let n = [-c; 128];
            let d = cosine_distance(&v, &n).unwrap();
            assert!((d - 2.0).abs() < EPS, "component {c:e}, opposite: got {d}");
        }
    }

    #[test]
    fn cosine_ignores_the_scale_of_either_operand() {
        // 1 − cos 90°, then 1 − cos 45°, from ordinary vectors; scaling either
        // operand by any factor — the two by different factors — must not move
        // the answer.
        let a = [3.0f32, 0.0, 4.0, 0.0];
        let pairs = [
            ([0.0f32, 5.0, 0.0, 0.0], 1.0),
            (
                [3.0f32, 0.0, 4.0, 5.0],
                1.0 - std::f32::consts::FRAC_1_SQRT_2,
            ),
        ];
        let scales = [1e-40f32, 1e-20, 1e-10, 1.0, 1e10, 1e20, 1e30];
        for (b, want) in pairs {
            for s in scales {
                for t in scales {
                    let sa: Vec<f32> = a.iter().map(|x| x * s).collect();
                    let tb: Vec<f32> = b.iter().map(|x| x * t).collect();
                    let d = cosine_distance(&sa, &tb).unwrap();
                    assert!(
                        (d - want).abs() < EPS,
                        "scales {s:e}, {t:e}: got {d}, want {want}"
                    );
                }
            }
        }
    }

    #[test]
    fn cosine_stays_within_zero_and_two() {
        // Parallel and opposite vectors sit at the ends of the range, where
        // rounding can push the similarity just past ±1. `[1,1,1]` against
        // `[0.1,0.1,0.1]` gave −2e-8 before the similarity was clamped. The
        // ends must hold exactly; how close to them the answer lands is only
        // as good as f32 sums over hundreds of equal terms, about 1e-5 at 768.
        const SUM_EPS: f32 = 1e-4;
        for dim in [3usize, 8, 128, 768] {
            let v: Vec<f32> = (0..dim)
                .map(|i| ((i * 7919) % 1000) as f32 / 1000.0 + 0.001)
                .collect();
            let ones = vec![1.0f32; dim];
            for s in [0.1f32, 0.3, 0.7, 1.3, 3.0, 1e-20, 1e20] {
                for base in [&ones, &v] {
                    let same: Vec<f32> = base.iter().map(|x| x * s).collect();
                    let opposite: Vec<f32> = same.iter().map(|x| -x).collect();
                    let d = cosine_distance(base, &same).unwrap();
                    assert!(
                        (0.0..=SUM_EPS).contains(&d),
                        "dim {dim}, scale {s:e}: got {d}"
                    );
                    let d = cosine_distance(base, &opposite).unwrap();
                    assert!(
                        (2.0 - SUM_EPS..=2.0).contains(&d),
                        "dim {dim}, scale {s:e}, opposite: got {d}"
                    );
                }
            }
        }
    }

    #[test]
    fn inner_product_basic() {
        assert!((inner_product(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap() - 32.0).abs() < EPS);
        assert!(
            (negative_inner_product(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap() + 32.0).abs()
                < EPS
        );
    }

    #[test]
    fn dimension_mismatch_errors() {
        let err = l2_distance(&[1.0, 2.0], &[1.0]).unwrap_err();
        assert_eq!(err, DistanceError::DimensionMismatch { left: 2, right: 1 });
    }
}
