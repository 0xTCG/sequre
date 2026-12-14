# Fixed point

_Defined in `stdlib/sequre/mpc/fp.codon`_

`mpc.fp` implements fixed-point truncation and scaling helpers for secret-shared values.

| Method | Signature | Description |
|---|---|---|
| `trunc` | `(a, modulus, k=MPC_NBIT_K+MPC_NBIT_F, m=MPC_NBIT_F)` | Fixed-point truncation (divides by $2^m$ under secret sharing on rings or prime fields) |
| `weighted_sum` | `(shares, weights, modulus, k, m)` | Compute $\sum_i w_i \cdot \text{shares}_i$ for public float weights with a single truncation |
| `truncation_allowed` | `()` | Return `False` inside `mpc.delayed_truncation()` |
| `require_truncation` | `(caller)` | Raise `ValueError` at every party if called inside `mpc.delayed_truncation()` (used by division, square root, and Decor) |
| `reset_stats` | `()` | Reset truncation counters |
| `print_stats` | `(file_stream=None)` | Print fixed-point truncation counts |
