# lau-information-theory

Shannon information theory for finite alphabets, in bits: entropy,
divergences, mutual information, discrete channel capacity by
Blahut–Arimoto, Huffman source coding, Kraft's inequality, two
closed-form rate–distortion functions, and the Fano / data-processing
bounds as computable quantities. Every function is a formula over
probability vectors or matrices the caller supplies.

```toml
[dependencies]
lau-information-theory = "0.2"
```

## Why it exists

How much uncertainty, redundancy, and channel throughput does a discrete
system have — exactly, from its distributions? The crate evaluates the
classical quantities; it does not estimate them from samples (no
plug-in bias correction, no Bayesian entropy estimator), does not
implement error-correcting codes, and does not compress data (Huffman
code *lengths* are computed; packing bits is the caller's job). For
sample statistics use
[flux-census](https://github.com/SuperInstance/flux-census); for
distributions and inference use
[lau-probability-theory](https://github.com/SuperInstance/lau-probability-theory).
Earlier documentation said the library "enforces mathematical
consistency" and that Kraft's inequality "guarantees" prefix-free codes
in this code; those phrasings overclaimed — the functions evaluate
bounds, they do not enforce anything. Corrected below.

## Theory

All logarithms are base 2 (bits) unless a base argument says otherwise.
$0\log 0 := 0$ throughout.

- **Entropy** $H(X) = -\sum p_i \log_2 p_i$. `shannon_entropy`
  returns NaN ("not known") unless its input is a genuine
  distribution: non-empty, every entry finite and non-negative, summing
  to 1 within 1e-6. `&[2.0, 2.0]` is not a probability vector and
  answers NaN — inputs are never silently renormalised. Differential entropy:
  Gaussian $h = \tfrac12\log_2(2\pi e\sigma^2)$, uniform
  $h = \log_2(b-a)$; both can be negative; out-of-domain
  parameters (negative variance, $b < a$) return NaN and degenerate
  ones (zero variance, $b = a$) return $-\infty$. (An earlier doc comment dropped the minus sign
  in $h = -\int f\log f$; the code was right, the comment is fixed.)
- **Divergences** $D(P\|Q) = \sum p_i\log_2(p_i/q_i)$,
  cross-entropy $H(P,Q) = -\sum p_i \log_2 q_i$, Jensen–Shannon
  $\tfrac12 D(P\|M) + \tfrac12 D(Q\|M)$, $M=(P+Q)/2$. Gibbs' inequality $D \ge 0$ and the JS
  bound $\le 1$ bit hold only for normalised $P, Q$. $D = +\infty$
  when $q_i = 0 < p_i$. Non-distribution entries, differing lengths
  and non-finite values answer NaN rather than panicking.
- **Mutual information** $I(X;Y) = \sum_{x,y} p(x,y)\log_2
  \frac{p(x,y)}{p(x)p(y)}$ from marginals and a joint `DMatrix`
  (rows = X, cols = Y), plus normalised variants and variation of
  information. `conditional_entropy` computes $H(X,Y)-H(X)$ from the
  supplied marginal: if the marginal is inconsistent with the joint,
  the result can be negative — consistency is the caller's obligation.
- **Channels.** `DiscreteMemorylessChannel` wraps a transition matrix
  with **columns** summing to 1 ($P(y|x)$, rows = outputs); `new`
  validates non-negativity and column sums to $10^{-9}$ and returns
  `Result<_, String>`. `capacity(max_iter, tol)` runs Blahut–Arimoto
  from a uniform input and returns (capacity in bits/use, achieving
  input distribution); convergence is by max change in the input
  distribution, and exhausting `max_iter` returns the current iterate
  without signalling non-convergence. Closed forms: BSC capacity
  $1 - H_2(p)$, BEC capacity $1-\varepsilon$.
- **Source coding.** `huffman_code(probs)` builds the Huffman tree
  (min-heap merge of the two lightest nodes) and returns codes, lengths,
  and expected length. For a normalised distribution with at least two
  symbols, $H(X) \le E\[L] < H(X)+1$; a single symbol gets the empty
  codeword, length 0. Empty, oversize (`MAX_SYMBOLS`) or
  non-distribution input returns `Err`. Zero-probability symbols
  still receive codewords. `kraft_sum`/`verify_kraft_inequality`
  evaluate $\sum 2^{-l_i} \le 1$; `kraft_optimal_lengths` gives
  $\lceil -\log_2 p_i \rceil$ lengths, and an empty
  vector for input that is not a distribution.
- **Rate–distortion** (closed forms, despite an earlier comment naming
  the Blahut algorithm): Bernoulli($p$) with Hamming distortion,
  $R(D) = H_2(p) - H_2(D)$ for $D < \min(p, 1-p)$, else 0; Gaussian
  with MSE, $R(D) = \tfrac12\log_2(\sigma^2/D)$ for $D < \sigma^2$,
  else 0, and $D(R) = \sigma^2 2^{-2R}$.
- **Inequalities.** `fano_inequality(P_e, |X|)` evaluates
  $H_2(P_e) + P_e\log_2(|X|-1)$, an upper bound on $H(X|\hat X)$;
  data-processing helpers compare mutual informations along a Markov
  chain. These return bound values/verdicts for supplied numbers; they
  prove nothing about a system the numbers did not come from.
- **Agent module**: entropy of an agent's state distribution, pairwise
  mutual information, and an information-bottleneck-style analysis —
  the same formulas applied to agent-shaped inputs.

## Worked example

$H(\tfrac12,\tfrac14,\tfrac18,\tfrac18) = 1.75$ bits exactly; Huffman
lengths for that distribution are 1,2,3,3 with $E\[L] = 1.75 = H$.
BSC with crossover 0.11: $C = 1 - H_2(0.11) \approx 0.5001$ bits/use.

```rust
use lau_information_theory::*;

let p = [0.5, 0.25, 0.125, 0.125];
assert_eq!(shannon_entropy(&p), 1.75);
let code = huffman_code(&p).unwrap();
assert_eq!(code.expected_length, 1.75);
assert!(verify_source_coding_bound(&p, &code.lengths));
assert!((bsc_capacity(0.11) - 0.500084041835472).abs() < 1e-12);
assert_eq!(bec_capacity(0.25), 0.75);
let (cap, input) = bsc_channel(0.11).capacity(200, 1e-12);
assert!((cap - bsc_capacity(0.11)).abs() < 1e-9);
assert!((input[0] - 0.5).abs() < 1e-6);
assert!((rate_distortion_bernoulli(0.3, 0.1) - 0.4122953056414115).abs() < 1e-12);
```

## API guide

Modules mirror the theory: `entropy`, `divergence`, `mutual_info`,
`channel`, `coding`, `kraft`, `rate_distortion`, `inequalities`,
`agent`; all items are re-exported at the crate root. Signatures take
`&[f64]` probability slices and `&nalgebra::DMatrix<f64>` joints.
Failure modes: bad input is refused — entropy-family and
divergence functions answer NaN on non-distribution or mismatched
input, `huffman_code` and `DiscreteMemorylessChannel::new` return
`Result<_, String>`; the remaining `f64` results follow the
sentinel/infinity conventions above. Costs are
linear in alphabet size, except capacity at
O(iterations × inputs × outputs) and Huffman at O(n log n).

## Honest limitations

- Finite alphabets only; continuous quantities are the two closed-form
  differential entropies and Gaussian rate–distortion.
- No estimation from samples: entropy of an empirical distribution is
  biased downward, and this crate will happily compute it without
  warning.
- Nothing renormalises: every entry point checks its inputs and
  answers NaN/`Err` for non-distributions rather than guessing.
- Blahut–Arimoto non-convergence is silent (see Theory).
- The inequality checks compare numbers you supply; they prove
  nothing about the system the numbers came from.

## Not this? Look next

- Need distributions, sampling, or hypothesis tests? Use
  [lau-probability-theory](https://github.com/SuperInstance/lau-probability-theory).
- Need descriptive statistics of a population? Use
  [flux-census](https://github.com/SuperInstance/flux-census).
- Need actual compression (bit packing, streaming)? Use a compression
  crate; this one computes code lengths and bounds.

## Goes with

Recipe: histogram a signal (caller-side) → `shannon_entropy` /
`mutual_information` for redundancy → `huffman_code` lengths for a
prefix code → `capacity` to check a noisy link budget before trusting
it. Companions:
[lau-signal-processing](https://github.com/SuperInstance/lau-signal-processing)
(produces the signals), and
[flux-census](https://github.com/SuperInstance/flux-census) (population
summaries feeding histograms). Handoff types: `&[f64]` distributions,
`DMatrix<f64>` joints/transition matrices, bits as `f64`.

## Help improve / expand

- `Result`-typed variants (`try_kl_divergence` etc.) instead of the
  NaN sentinel; additive only.
- Report Blahut–Arimoto convergence (iterations used, final delta) in a
  new return type; `capacity` keeps its signature.
- A normalised distribution violating $H \le E\[L] < H+1$ under
  `huffman_code` falsifies the coding claim — submit it.

## References

- Shannon, C. E. (1948). A mathematical theory of communication.
  *Bell System Technical Journal* 27(3), 379–423.
- Cover, T. M. & Thomas, J. A. (2006). *Elements of Information
  Theory*, 2nd ed. Wiley. (Entropy, channels, rate–distortion, Fano.)
- Blahut, R. (1972). Computation of channel capacity and rate-distortion
  functions. *IEEE Trans. Information Theory* 18(4), 460–473.
- Huffman, D. A. (1952). A method for the construction of
  minimum-redundancy codes. *Proc. IRE* 40(9), 1098–1101.

MIT. Dependencies: `nalgebra`, `serde`.
