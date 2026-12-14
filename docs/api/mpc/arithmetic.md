# Arithmetic and polynomials

Protocols on additive shares: Beaver-triple multiplication and polynomial evaluation. `Sharetensor` operators call these automatically; use them directly only when working with raw shares.

## `mpc.arithmetic`

_Defined in `stdlib/sequre/mpc/arithmetic.codon`_

Beaver-triple secure arithmetic over secret-shared values.

| Method | Signature | Description |
|---|---|---|
| `add_public` | `(x, a, modulus)` | Add public `a` to secret-shared `x` (added at CP1 only; other parties return `x`) |
| `multiply` | `(a, b, modulus)` | Beaver-triple element-wise multiplication |
| `multiply_matmul` | `(a, b, modulus)` | Beaver-triple matrix multiplication |
| `inner_prod` | `(a, modulus)` | Secure inner product of secret-shared vectors |
| `beaver_inner_prod` | `(ar, am, modulus)` | Inner product on pre-partitioned Beaver shares |
| `beaver_inner_prod_pair` | `(ar, am, br, bm, modulus)` | Pairwise inner product on pre-partitioned Beaver shares |
| `multiply_bulk` | `(a, b, modulus)` | Batch element-wise multiplication over a list of matrices |
| `multiply_mat_bulk` | `(a, b, modulus)` | Batch matrix multiplication over a list of matrices |
| `validate_partitions` | `(x, x_r, r, modulus, message)` | Debug helper: assert Beaver partitions are valid |
| `reset_stats` | `()` | Reset arithmetic counters |
| `print_stats` | `(file_stream=None)` | Print arithmetic stats (partitions, reconstructions) |

## `mpc.polynomial`

_Defined in `stdlib/sequre/mpc/polynomial.codon`_

Polynomial operations over secret-shared values, including Lagrange interpolation and power evaluation.

| Method | Signature | Description |
|---|---|---|
| `lagrange_interp` | `(x: list[int], y, modulus)` | Lagrange interpolation on `(x, y)` modulo a prime (raises `ValueError` for power-of-two moduli) |
| `lagrange_interp_simple` | `(y, modulus)` | Lagrange interpolation with implicit $x = [1, 2, \ldots, n]$ |
| `table_lookup` | `(x, table_id, modulus)` | Evaluate a polynomial lookup table on `x` (field `MPC_FIELD_SIZE` only; raises `ValueError` on other moduli) |
| `powers` | `(x, power, modulus)` | Compute $[x^0, x^1, \ldots, x^{\text{power}}]$ using Beaver triples and Pascal's triangle |
| `powers_cached` | `(x_r, r, power, modulus)` | Same as `powers`, using a pre-computed Beaver partition `(x_r, r)` |
| `evaluate_poly` | `(x, coeff, modulus)` | Evaluate polynomials with coefficient matrix `coeff` at secret-shared points `x` |
| `get_pascal_matrix` | `(power)` | Get (cached) Pascal's triangle matrix up to `power` |
| `calculate_pascal_matrix` | `(pow)` | Compute Pascal's triangle matrix up to `pow` |

*(For `table_lookup`, tables are built for `MPC_FIELD_SIZE` on their first lookup.)*
