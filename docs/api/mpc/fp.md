# Fixed point

`mpc.fp` holds the truncation protocol that follows every fixed-point product.

_Defined in `stdlib/sequre/mpc/fp.codon`_

Fixed-point arithmetic protocols for secret-shared values.

| Method | Signature | Description |
|---|---|---|
| `trunc` | `(a, modulus, k=MPC_NBIT_K+MPC_NBIT_F, m=MPC_NBIT_F)` | Fixed-point truncation. Divides by $2^m$ under the secret-sharing. Supports both power-of-two and prime moduli |
| `reset_stats` | `()` | Reset truncation counters |
| `print_stats` | `(file_stream=None)` | Print fixed-point stats (truncation count) |
| `weighted_sum` | `(shares, weights, modulus, k, m)` | $\sum_i w_i \cdot \text{shares}_i$ for public float weights, with one truncation |
| `truncation_allowed` | `()` | `False` inside `mpc.delayed_truncation()` |
| `require_truncation` | `(caller)` | Raise `ValueError` at every party when called inside `mpc.delayed_truncation()` (division, square root and Decor call it) |
