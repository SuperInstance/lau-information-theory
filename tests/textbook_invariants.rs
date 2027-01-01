use lau_information_theory::*;

#[test]
fn entropy_bounds_and_refusal() {
    // 0.2.0 documented derivation: non-distributions are refused (NaN),
    // never renormalised. The textbook 0.1.1 slice pinned the old
    // "[2.0, 2.0] -> 1 bit" behaviour; that assertion is replaced, not
    // dropped -- the sum-based invariant is still checked by
    // tests/repair.rs::bad_input_is_not_known.
    assert!(shannon_entropy(&[2.0, 2.0]).is_nan()); // refused
    assert_eq!(shannon_entropy(&[1.0, 0.0]), 0.0);
    assert!((shannon_entropy(&[0.25; 4]) - 2.0).abs() < 1e-12);
}

#[test]
fn huffman_source_coding_bound() {
    for p in [
        &[0.5, 0.25, 0.125, 0.125][..],
        &[0.7, 0.2, 0.1][..],
        &[0.25; 4][..],
    ] {
        let code = huffman_code(p).unwrap();
        let h = shannon_entropy(p);
        assert!(code.expected_length >= h - 1e-12);
        assert!(code.expected_length < h + 1.0);
        assert!(kraft_sum(&code.lengths) <= 1.0 + 1e-12);
    }
}

#[test]
fn channel_capacities_and_kl() {
    assert!((bsc_capacity(0.0) - 1.0).abs() < 1e-12);
    assert!((bsc_capacity(0.5)).abs() < 1e-12);
    assert_eq!(bec_capacity(0.25), 0.75);
    assert!(kl_divergence(&[0.5, 0.5], &[0.5, 0.5]).abs() < 1e-12);
    assert!(kl_divergence(&[0.9, 0.1], &[0.5, 0.5]) > 0.0);
    assert_eq!(kl_divergence(&[0.5, 0.5], &[1.0, 0.0]), f64::INFINITY);
    let js = js_divergence(&[1.0, 0.0], &[0.0, 1.0]);
    assert!((js - 1.0).abs() < 1e-12);
}
