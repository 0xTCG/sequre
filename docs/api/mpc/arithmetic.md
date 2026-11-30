# Arithmetic and polynomials

Protocols on additive shares: multiplication with Beaver triples, and polynomial evaluation. The operators of
`Sharetensor` call these; you need them directly only when you work on raw shares.

## `mpc.arithmetic`

_Defined in `stdlib/sequre/mpc/arithmetic.codon`_

Beaver-triple based secure arithmetic over secret-shared values.

| Method | Signature | Description |
|---|---|---|
| `add_public` | `(x, a, modulus)` | Add a public value `a` to secret-shared `x` (only at party 1; the other parties return `x` itself) |
| `multiply` | `(a, b, modulus)` | Beaver-triple secure element-wise multiplication |
| `multiply_matmul` | `(a, b, modulus)` | Beaver-triple secure matrix multiplication |
| `inner_prod` | `(a, modulus)` | Secure inner product of secret-shared vectors |
| `beaver_inner_prod` | `(ar, am, modulus)` | Inner product on pre-partitioned Beaver shares |
| `beaver_inner_prod_pair` | `(ar, am, br, bm, modulus)` | Pairwise inner product on pre-partitioned Beaver shares |
| `multiply_bulk` | `(a, b, modulus)` | Batch element-wise multiplication over a list of matrices |
| `multiply_mat_bulk` | `(a, b, modulus)` | Batch matrix multiplication over a list of matrices |
| `validate_partitions` | `(x, x_r, r, modulus, message)` | Debug utility: assert that Beaver partitions are correct |
| `reset_stats` | `()` | Reset arithmetic operation counters |
| `print_stats` | `(file_stream=None)` | Print arithmetic stats (partitions, reconstructions) |

## `mpc.polynomial`

_Defined in `stdlib/sequre/mpc/polynomial.codon`_

Polynomial operations over secret-shared values, including Lagrange interpolation and power computation.

| Method | Signature | Description |
|---|---|---|
| `lagrange_interp` | `(x: list[int], y, modulus)` | Lagrange interpolation on given `(x, y)` points, modulo a prime (a power-of-two modulus raises `ValueError`) |
| `lagrange_interp_simple` | `(y, modulus)` | Lagrange interpolation with implicit $x = [1, 2, \ldots, n]$ |
| `table_lookup` | `(x, table_id, modulus)` | Evaluate a polynomial lookup table on secret-shared `x`. The tables are built for the field (`MPC_FIELD_SIZE`), each on its first lookup; another modulus raises `ValueError` |
| `powers` | `(x, power, modulus)` | Compute all powers $[x^0, x^1, \ldots, x^{\text{power}}]$ of a secret-shared value using Beaver triples and Pascal's triangle |
| `powers_cached` | `(x_r, r, power, modulus)` | Same as `powers`, but with pre-computed Beaver partition `(x_r, r)` |
| `evaluate_poly` | `(x, coeff, modulus)` | Evaluate polynomials defined by `coeff` matrix at secret-shared points `x` |
| `get_pascal_matrix` | `(power)` | Get (cached) Pascal triangle matrix up to given power |
| `calculate_pascal_matrix` | `(pow)` | Compute Pascal triangle matrix up to given power |
