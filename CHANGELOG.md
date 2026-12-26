# Changelog

## 0.2.0

- `verify_fano_inequality` computed H(Y|X) instead of H(X|Y), and a too-large error probability.
- Input that is not a distribution now gives NaN, an empty result or an error instead of being renormalised or partly ignored.
- `verify_kraft_inequality` is exact and counts a length of 0 as the empty codeword.
- `kraft_optimal_lengths` could loop forever on input that did not sum to 1.
- `huffman_code` and `information_bottleneck` return `Result`.
- `information_bottleneck` no longer favours clusters that give zero probability to an observed outcome.
- `capacity` stops on a proven bound of the distance to the capacity.
- README lists only functions that exist.
