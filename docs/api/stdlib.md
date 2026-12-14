# Secure Standard Library

_Defined in `stdlib/sequre/stdlib/`_

Sequre's standard library provides secure operations that run identically on `Sharetensor`, Shechi's multiparty types, and plaintext arrays.

## Nonlinear functions

`sequre.stdlib.nonlinear` (`exp`, `sigmoid`, `tanh`, `sin`, `log`, `softmax`, and more) and the Decor package are documented on their own page: [Nonlinear functions](nonlinear.md).

## Built-in functions

_Defined in `stdlib/sequre/stdlib/builtin.codon`_

### Element-wise operations

| Function | Signature | Description |
|---|---|---|
| `sign` | `sign(mpc, x)` | Secure sign (`+1` or `-1` per element) |
| `abs` | `abs(mpc, x)` | Secure absolute value |
| `maximum` | `maximum(mpc, x, y)` | Element-wise maximum |
| `minimum` | `minimum(mpc, x, y)` | Element-wise minimum |
| `clip` | `clip(mpc, x, low, high)` | Clamp values to `[low, high]` |
| `argmax` | `argmax(mpc, x)` | Index and value of maximum element *(currently broken; do not use)* |
| `cov_max` | `cov_max(mpc, x)` | Covariance maximum: `maximum(x, x.T)` |

### Matrix operations

| Function | Signature | Description |
|---|---|---|
| `inv` | `inv(mpc, x)` | Matrix inverse (up to 3 × 3, via closed-form determinants) |

!!! note
    On multiparty types (`MPU`, `MPP`, `MPA`), `inv` automatically switches to MPC via `via_mpc`.

### Chebyshev approximations

Legacy helpers for approximating transcendental functions via **Chebyshev polynomial interpolation** on a target interval using the [Clenshaw recurrence](https://en.wikipedia.org/wiki/Clenshaw_algorithm).

| Function | Signature | Approximates |
|---|---|---|
| `chebyshev_exp` | `chebyshev_exp(mpc, x, interval)` | $e^x$ |
| `chebyshev_sigmoid` | `chebyshev_sigmoid(mpc, x, interval)` | $\frac{1}{1 + e^{-x}}$ |
| `chebyshev_log` | `chebyshev_log(mpc, x, interval)` | $\ln(x)$ |
| `chebyshev_mul_inv` | `chebyshev_mul_inv(mpc, x, interval)` | $\frac{1}{x}$ |
| `chebyshev_sqrt` | `chebyshev_sqrt(mpc, x, interval)` | $\sqrt{x}$ |
| `chebyshev_sqrt_inv` | `chebyshev_sqrt_inv(mpc, x, interval)` | $\frac{1}{\sqrt{x}}$ |

The polynomial degree defaults to `CHEBYSHEV_DEGREE` (`20`).

```python
from sequre.stdlib.builtin import chebyshev_sigmoid, clip

shifted = clip(mpc, dot_product, -50.0, 10.0)
result = chebyshev_sigmoid(mpc, shifted, (-50.0, 10.0))
```

!!! note
    `chebyshev_*` functions are kept for compatibility; they evaluate the same interpolants as `nonlinear.approx` and `method="chebyshev"` in [`sequre.stdlib.nonlinear`](nonlinear.md).

## Chebyshev interpolation engine

_Defined in `stdlib/sequre/stdlib/chebyshev.codon`_

Low-level helpers backing the Chebyshev approximations above:

| Function | Signature | Description |
|---|---|---|
| `chebyshev_nodes` | `chebyshev_nodes(n, interval)` | Compute `n` Chebyshev nodes on `interval` |
| `chebyshev_coeffs` | `chebyshev_coeffs(op, nodes, interval)` | Compute Chebyshev polynomial coefficients for `op` |
| `chebyshev_evaluate` | `chebyshev_evaluate(mpc, x, coeffs, interval)` | Evaluate a Chebyshev polynomial on secure data |
| `via_chebyshev` | `via_chebyshev(mpc, x, op, interval, degree, evaluation="clenshaw")` | Compute nodes, fit coefficients, and evaluate `op` end-to-end |

**`via_chebyshev` `evaluation` modes:**

- **`"clenshaw"`** *(default)*: Clenshaw recurrence in `2 * degree + 2` rounds.
- **`"decor"`:** Monomial form via Decor's polynomial decomposition (constant rounds, though admissibility limits the degree to about 12 for `sigmoid` on `(-8, 8)` at $F = 32$).
- **`"naive"`:** Evaluates secure powers directly; rejected if estimated error exceeds `DECOR_TOLERANCE` (beyond degree 24 for `sigmoid` on `(-8, 8)` at $F = 32$).

Both `"decor"` and `"naive"` reject very wide intervals whose rescaling to `[-1, 1]` alone exceeds the error tolerance ($\propto \max(\lvert a \rvert, \lvert b \rvert)\, 2^{-F}$).

```python
from sequre.stdlib.chebyshev import via_chebyshev
import math

result = via_chebyshev(mpc, x, math.tanh, (-5.0, 5.0), degree=16)
```

## Linear algebra

_Defined in `stdlib/sequre/stdlib/lin_alg.codon`_

All functions are `@sequre`-decorated and work on both `Sharetensor` and multiparty types:

| Function | Signature | Description |
|---|---|---|
| `l2` | `l2(mpc, data)` | Pairwise $L_2$ distance matrix |
| `householder` | `householder(mpc, x)` | Householder reflection vector |
| `qr_fact_square` | `qr_fact_square(mpc, A)` | QR factorization of a square matrix; returns `(Q, R)` |
| `tridiag` | `tridiag(mpc, A)` | Householder tridiagonalization; returns `(T, Q)` |
| `eigen_decomp` | `eigen_decomp(mpc, A)` | Eigendecomposition via QR iteration; returns `(V, L)` |
| `orthonormalize` | `orthonormalize(mpc, A)` | Gram-Schmidt orthonormalization via Householder reflections |

```python
from sequre.stdlib.lin_alg import eigen_decomp, orthonormalize

V, eigenvalues = eigen_decomp(mpc, covariance_matrix)
Q = orthonormalize(mpc, sketch_matrix)
```

## Fixed-point arithmetic

_Defined in `stdlib/sequre/stdlib/fp.codon`_

Iterative fixed-point division, inverse, and square root using Goldschmidt/Newton iterations and normalizer scaling (`mpc.bitwise.normalizer` on the ring; the field normalizer on the field):

| Function | Signature | Description |
|---|---|---|
| `fp_div` | `fp_div(mpc, a, b)` | Secure division $a / b$ |
| `fp_mul_inv` | `fp_mul_inv(mpc, b)` | Secure multiplicative inverse $1 / b$ |
| `fp_sqrt` | `fp_sqrt(mpc, a)` | Secure square root; returns `(sqrt, 1 / sqrt)` |

All three use `@flatten` to handle matrices transparently and raise `ValueError` if called inside `mpc.delayed_truncation()`.

!!! warning
    Convergence depends on the fixed-point precision settings (`MPC_NBIT_K`, `MPC_NBIT_F`).

## Bit-decomposition protocols

_Defined in `stdlib/sequre/stdlib/protocols.codon`_

Internal bit-level building blocks used by comparison operators on `Sharetensor` values:

| Function | Signature | Description |
|---|---|---|
| `prefix_carry` | `prefix_carry(mpc, s, p, k)` | Prefix carry computation (Damgård et al., 2006) |
| `carries` | `carries(mpc, a_bits, b_bits)` | Carry-overs when adding two shared bit vectors |
| `bit_add` | `bit_add(mpc, a_bits, b_bits)` | Bitwise addition of shared bit decompositions |
| `bit_decomposition` | `bit_decomposition(mpc, a, bitlen, small_mod, mod)` | Decompose secret-shared values into shared bits |

!!! note
    Most users interact with comparisons (`>`, `<`) through standard operator overloads rather than calling these directly.
