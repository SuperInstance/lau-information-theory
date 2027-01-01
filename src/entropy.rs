//! Entropy: discrete Shannon entropy, differential entropy, joint and conditional entropy.

use nalgebra::DMatrix;
use serde::{Deserialize, Serialize};

pub(crate) const SUM_TOLERANCE: f64 = 1e-6;

/// Non-empty, finite, non-negative and summing to 1.
pub(crate) fn is_distribution(values: impl Iterator<Item = f64>) -> bool {
    let mut sum = 0.0;
    for v in values {
        if !(v.is_finite() && v >= 0.0) {
            return false;
        }
        sum += v;
    }
    (sum - 1.0).abs() <= SUM_TOLERANCE
}

/// `marginal` is a distribution and equals the row (or column) sums of `joint`.
pub(crate) fn marginal_matches(marginal: &[f64], joint: &DMatrix<f64>, rows: bool) -> bool {
    let n = if rows { joint.nrows() } else { joint.ncols() };
    marginal.len() == n
        && is_distribution(marginal.iter().copied())
        && is_distribution(joint.iter().copied())
        && marginal.iter().enumerate().all(|(i, &m)| {
            let sum: f64 = if rows {
                joint.row(i).iter().sum()
            } else {
                joint.column(i).iter().sum()
            };
            (sum - m).abs() <= SUM_TOLERANCE
        })
}

/// Compute Shannon entropy H(X) = -Σ p(x) log₂ p(x) for a discrete distribution.
/// Returns NaN ("not known") unless `probs` is a distribution: not empty, every
/// entry finite and non-negative, summing to 1 within 1e-6.
pub fn shannon_entropy(probs: &[f64]) -> f64 {
    if !is_distribution(probs.iter().copied()) {
        return f64::NAN;
    }
    -probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| p * p.log2())
        .sum::<f64>()
}

/// Compute differential entropy h(X) = -∫ f(x) log₂ f(x) dx for a Gaussian distribution
/// with the given variance.
pub fn differential_entropy_gaussian(variance: f64) -> f64 {
    if variance < 0.0 {
        return f64::NAN;
    }
    if variance == 0.0 {
        return f64::NEG_INFINITY;
    }
    0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E * variance).log2()
}

/// Compute uniform differential entropy h(X) = log₂(b - a) over \[a, b\].
pub fn differential_entropy_uniform(a: f64, b: f64) -> f64 {
    if b < a {
        return f64::NAN;
    }
    if b == a {
        return f64::NEG_INFINITY;
    }
    (b - a).log2()
}

/// Joint entropy H(X,Y) from a joint probability matrix.
/// The matrix is organized with rows = X values, cols = Y values.
pub fn joint_entropy(joint: &DMatrix<f64>) -> f64 {
    if !is_distribution(joint.iter().copied()) {
        return f64::NAN;
    }
    -joint
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| p * p.log2())
        .sum::<f64>()
}

/// Conditional entropy H(Y|X) = H(X,Y) - H(X).
/// Takes marginal of X and the joint distribution.
pub fn conditional_entropy(marginal_x: &[f64], joint: &DMatrix<f64>) -> f64 {
    if !marginal_matches(marginal_x, joint, true) {
        return f64::NAN;
    }
    joint_entropy(joint) - shannon_entropy(marginal_x)
}

/// Configuration for entropy computation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntropyConfig {
    /// Base of the logarithm (default: 2 for bits).
    pub base: f64,
}

impl Default for EntropyConfig {
    fn default() -> Self {
        Self { base: 2.0 }
    }
}

/// Compute Shannon entropy with a custom log base.
pub fn shannon_entropy_with_base(probs: &[f64], base: f64) -> f64 {
    if !(base > 0.0 && base != 1.0 && base.is_finite()) {
        return f64::NAN;
    }
    shannon_entropy(probs) / base.log2()
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_uniform_entropy() {
        // Fair coin: H = 1 bit
        let probs = &[0.5, 0.5];
        assert_relative_eq!(shannon_entropy(probs), 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_fair_die_entropy() {
        // Fair 6-sided die: H = log₂(6)
        let probs = &[1.0 / 6.0; 6];
        assert_relative_eq!(shannon_entropy(probs), 6f64.log2(), epsilon = 1e-10);
    }

    #[test]
    fn test_deterministic_entropy() {
        // Deterministic: H = 0
        let probs = &[1.0, 0.0, 0.0];
        assert_relative_eq!(shannon_entropy(probs), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_empty_entropy() {
        assert!(shannon_entropy(&[]).is_nan());
    }

    #[test]
    fn test_entropy_upper_bound() {
        // H(X) ≤ log₂(|X|) — uniform maximizes
        let n = 8;
        let uniform = vec![1.0 / n as f64; n];
        let skewed = vec![0.9, 0.1];
        assert!(shannon_entropy(&uniform) >= shannon_entropy(&skewed));
    }

    #[test]
    fn test_entropy_nonnegative() {
        let probs = &[0.3, 0.4, 0.3];
        assert!(shannon_entropy(probs) >= 0.0);
    }

    #[test]
    fn test_differential_entropy_gaussian_unit_variance() {
        // h(N(0,1)) = 0.5 * log₂(2πe)
        let expected = 0.5 * (2.0 * std::f64::consts::PI * std::f64::consts::E).log2();
        assert_relative_eq!(
            differential_entropy_gaussian(1.0),
            expected,
            epsilon = 1e-10
        );
    }

    #[test]
    fn test_differential_entropy_uniform() {
        // U(0,1): h = log₂(1) = 0
        assert_relative_eq!(differential_entropy_uniform(0.0, 1.0), 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_joint_entropy_independent() {
        // H(X,Y) = H(X) + H(Y) when independent
        let px = &[0.5, 0.5];
        let py = &[0.5, 0.5];
        let joint = DMatrix::from_row_slice(2, 2, &[0.25, 0.25, 0.25, 0.25]);
        let h_x = shannon_entropy(px);
        let h_y = shannon_entropy(py);
        let h_xy = joint_entropy(&joint);
        assert_relative_eq!(h_xy, h_x + h_y, epsilon = 1e-10);
    }

    #[test]
    fn test_conditional_entropy() {
        // For independent X,Y: H(Y|X) = H(Y)
        let px = &[0.5, 0.5];
        let py = &[0.5, 0.5];
        let joint = DMatrix::from_row_slice(2, 2, &[0.25, 0.25, 0.25, 0.25]);
        let h_y_given_x = conditional_entropy(px, &joint);
        let h_y = shannon_entropy(py);
        assert_relative_eq!(h_y_given_x, h_y, epsilon = 1e-10);
    }

    #[test]
    fn test_entropy_with_nats() {
        let probs = &[0.5, 0.5];
        let h_bits = shannon_entropy(probs);
        let h_nats = shannon_entropy_with_base(probs, std::f64::consts::E);
        assert_relative_eq!(h_nats, h_bits * 2.0_f64.ln(), epsilon = 1e-10);
    }
}
