use lau_information_theory::*;
use nalgebra::DMatrix;

fn rng(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        (s >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[test]
fn fano_uses_entropy_of_x_given_y() {
    // Y takes four values and determines the fair bit X.
    let joint = DMatrix::from_row_slice(2, 4, &[0.25, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25]);
    let r = verify_fano_inequality(&[0.5, 0.5], &joint);
    assert!(r.conditional_entropy.abs() < 1e-9 && r.error_probability.abs() < 1e-9);
    assert!(r.is_satisfied);
}

#[test]
fn fano_matches_a_direct_computation() {
    let mut next = rng(1);
    for _ in 0..500 {
        let (nx, ny) = (2 + (next() * 4.0) as usize, 1 + (next() * 5.0) as usize);
        let mut joint = DMatrix::from_fn(nx, ny, |_, _| next());
        joint /= joint.sum();
        let px: Vec<f64> = joint.row_iter().map(|r| r.sum()).collect();
        let (mut h, mut correct) = (0.0, 0.0);
        for col in joint.column_iter() {
            let py = col.sum();
            h -= col.iter().map(|&p| p * (p / py).log2()).sum::<f64>();
            correct += col.max();
        }
        let r = verify_fano_inequality(&px, &joint);
        assert!((r.conditional_entropy - h).abs() < 1e-9);
        assert!((r.error_probability - (1.0 - correct)).abs() < 1e-9);
        assert!(r.is_satisfied);
    }
}

#[test]
fn bad_input_is_not_known() {
    assert!(shannon_entropy(&[-0.5, 1.5]).is_nan());
    assert!(shannon_entropy(&[2.0, 2.0]).is_nan());
    assert!(kl_divergence(&[1.0], &[0.5, 0.5]).is_nan());
    let joint = DMatrix::from_row_slice(2, 2, &[0.5, 0.0, 0.0, 0.5]);
    assert!(mutual_information(&[0.9, 0.1], &[0.5, 0.5], &joint).is_nan());
    let nan = DMatrix::from_row_slice(1, 1, &[f64::NAN]);
    assert!(DiscreteMemorylessChannel::new(nan).is_err());
}

#[test]
fn kraft_is_exact_and_counts_the_empty_word() {
    assert!(!verify_kraft_inequality(&[0, 1]).is_valid);
    assert!(!verify_kraft_inequality(&[1, 1, 40]).is_valid);
    assert!(verify_kraft_inequality(&[1, 2, 3, 3]).is_valid);
}

#[test]
fn optimal_lengths_of_bad_input_return() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || tx.send(kraft_optimal_lengths(&[0.6; 4])));
    let got = rx.recv_timeout(std::time::Duration::from_secs(5));
    assert!(got.expect("did not return").is_empty());
}
