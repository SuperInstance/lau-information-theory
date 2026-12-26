//! Kraft inequality verification.

use serde::{Deserialize, Serialize};

/// Check the Kraft inequality exactly. A length of 0 is the empty codeword,
/// which leaves room for no other.
pub fn verify_kraft_inequality(lengths: &[usize]) -> KraftResult {
    KraftResult {
        lengths: lengths.to_vec(),
        kraft_sum: kraft_sum(lengths),
        is_valid: kraft_holds(lengths),
    }
}

fn kraft_holds(lengths: &[usize]) -> bool {
    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();
    // Unused codewords at the current depth, capped: there are never more
    // than `sorted.len()` left to place.
    let cap = sorted.len() as u128;
    let (mut free, mut depth) = (1u128, 0usize);
    for l in sorted {
        let shift = (l - depth).min(64) as u32;
        free = (free << shift).min(cap);
        depth = l;
        if free == 0 {
            return false;
        }
        free -= 1;
    }
    true
}

/// The sum of 2^(-l) over all lengths.
pub fn kraft_sum(lengths: &[usize]) -> f64 {
    lengths
        .iter()
        .map(|&l| 2.0_f64.powi(-(l.min(2000) as i32)))
        .sum()
}

/// Shannon code lengths, ceil(-log2 p). A symbol with p = 0 gets no codeword,
/// reported as length 0. Empty if `probs` is not a distribution.
pub fn kraft_optimal_lengths(probs: &[f64]) -> Vec<usize> {
    crate::coding::optimal_code_lengths(probs)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KraftResult {
    /// Code lengths.
    pub lengths: Vec<usize>,
    /// Kraft sum Σ 2^(-l_i).
    pub kraft_sum: f64,
    /// Whether the Kraft inequality is satisfied.
    pub is_valid: bool,
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_kraft_valid_code() {
        // Lengths [1, 2, 3, 3]: sum = 0.5 + 0.25 + 0.125 + 0.125 = 1.0
        let result = verify_kraft_inequality(&[1, 2, 3, 3]);
        assert!(result.is_valid);
        assert_relative_eq!(result.kraft_sum, 1.0, epsilon = 1e-10);
    }

    #[test]
    fn test_kraft_invalid_code() {
        // Lengths [1, 1, 1]: sum = 0.5 + 0.5 + 0.5 = 1.5 > 1
        let result = verify_kraft_inequality(&[1, 1, 1]);
        assert!(!result.is_valid);
    }

    #[test]
    fn test_kraft_trivial() {
        // Single code of length 1
        let result = verify_kraft_inequality(&[1]);
        assert!(result.is_valid);
    }

    #[test]
    fn test_kraft_empty() {
        let result = verify_kraft_inequality(&[]);
        assert!(result.is_valid);
        assert_relative_eq!(result.kraft_sum, 0.0, epsilon = 1e-10);
    }

    #[test]
    fn test_kraft_huffman_satisfies() {
        use crate::coding::huffman_code;
        let probs = &[0.4, 0.3, 0.2, 0.1];
        let code = huffman_code(probs).unwrap();
        let result = verify_kraft_inequality(&code.lengths);
        assert!(result.is_valid);
    }

    #[test]
    fn test_kraft_optimal_lengths() {
        let probs = &[0.5, 0.25, 0.125, 0.125];
        let lengths = kraft_optimal_lengths(probs);
        let result = verify_kraft_inequality(&lengths);
        assert!(result.is_valid);
    }

    #[test]
    fn test_kraft_sum_known() {
        assert_relative_eq!(kraft_sum(&[1, 2, 3, 3]), 1.0, epsilon = 1e-10);
    }
}
