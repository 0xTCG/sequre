# Nonlinear functions

_Defined in `stdlib/sequre/stdlib/nonlinear.codon`_

`sequre.stdlib.nonlinear` evaluates nonlinear functions on plaintext values and on every secure type through a single API. This page is the reference for signatures, methods, intervals, precision, and communication cost; see the [Nonlinear functions guide](../guides/nonlinear-functions.md) for an introduction.

## How Decor works

Beaver triples multiply secret values using precomputed dealer randomness that satisfies $xy = (x - a)(y - b) + (x - a)b + (y - b)a + ab$. **Decor** (*Delegated Computation on Randomness*, Smajlović et al., IEEE S&P 2026) generalizes this to any function with an addition rule $f(u + v) = G(g(u), h(v))$ where $G$ is cheap in MPC:

1. The dealer secret-shares $h(r)$ for a fresh random mask $r$.
2. The parties open $x - r$ and evaluate $g(x - r)$ in plaintext.
3. The parties combine $g(x - r)$ with the shares of $h(r)$.

Because the nonlinear evaluation runs on plaintext, Decor achieves fixed-point precision in a constant number of rounds:

- **Exponentials and hyperbolics:** $e^{u + v} = e^u e^v$ gives `exp`; `sinh` and `cosh` use their addition theorems.
- **Polynomials:** $P(u + v) = \sum_j P^{(j)}(u)\, v^j / j!$ handles `polynomial` and `"taylor"`.
- **Trigonometry:** $\sin(u + v) = \sin u \cos v + \cos u \sin v$ gives `sin` and `cos` for any input (no interval); `tan` and `cot` add a division.
- **Sigmoids:** `sigmoid` and `tanh` are evaluated as ratios of exponential terms followed by one division.

## Functions

| Function | Signature | Default method |
|---|---|---|
| `exp`, `sinh`, `cosh` | `f(mpc, x, method="decor", interval=(0, 0), degree=0, clip=False, tolerance=DECOR_TOLERANCE)` | `"decor"` on default interval |
| `sigmoid`, `tanh` | `f(mpc, x, method="auto", interval=(0, 0), degree=0, clip=False, tolerance=DECOR_TOLERANCE)` | `"auto"` on default interval |
| `sin`, `cos`, `tan`, `cot` | `f(mpc, x, method="decor", interval=(0, 0), degree=0, clip=False, tolerance=DECOR_TOLERANCE)` | `"decor"`, any radian input |
| `inv` | `f(mpc, x, method="decor", interval=(0, 0), degree=0, clip=False, tolerance=DECOR_TOLERANCE)` | `"decor"` division ($2^{-(F-12)} \le \lvert x \rvert \le 2^{K-F-2}$) |
| `log`, `erf` | `f(mpc, x, method="chebyshev", interval=(0, 0), degree=0, clip=False, tolerance=DECOR_TOLERANCE)` | `"chebyshev"`, degree 20 |
| `softmax` | `softmax(mpc, x, method="decor", shift="max", width=16.0, offset=0.0, degree=0)` | `"decor"` exp, row-wise |
| `polynomial` | `polynomial(mpc, x, coeffs, interval, method="decor", clip=False, tolerance=DECOR_TOLERANCE)` | `"decor"` polynomial decomposition |
| `approx` | `approx(mpc, x, op, interval, method="chebyshev", degree=0, clip=False)` | `"chebyshev"` (or `"fourier"`) for any plaintext `op` |
| `default_interval` | `default_interval(func, method="decor")` | Returns the default interval (Taylor has none) |
| `auto_degree` | `auto_degree(func, interval=(0, 0), tolerance=DECOR_TOLERANCE)` | Returns the Chebyshev degree `"auto"` selects on field shares |

**Notes on the helper functions:**

- **`approx(mpc, x, op, interval, ...)`:** Approximates any one-argument plaintext float function `op` using Chebyshev interpolation or a Fourier series.
- **`polynomial(mpc, x, coeffs, interval)`:** Evaluates $\sum_k c_k x^k$ via Decor's polynomial decomposition in constant rounds.
- **`softmax(mpc, x, ...)`:** Computes row-wise softmax (or over the whole 1-D vector). Inputs are shifted by the row maximum (`shift="max"`) or a public offset (`shift="fixed"`, avoiding comparisons) and evaluated on $(-\text{width}, 0]$.
- **`auto_degree(func, interval, tolerance)`:** Picks the smallest Chebyshev degree whose truncation (ignoring coefficients within double-precision noise) stays within half of $\max(\text{Decor's bound},\; 2^{-44})$ (`NONLINEAR_AUTO_FLOOR`). On default intervals, this selects degrees `35` (`sigmoid`) and `39` (`tanh`) at $F = 32$, and `99` and `107` at $F = 64$.
- An unsupported `(func, method)` pair (such as Decor for `log`) is a compile-time error.

## Methods

Every named function accepts `method` as a compile-time string (`"decor"`, `"auto"`, `"chebyshev"`, `"fourier"`, or `"taylor"`). Passing `interval=(0, 0)` or `degree=0` selects the method's defaults.

| Method | How it computes | Supported functions | Default for |
|---|---|---|---|
| `"decor"` | Exact function up to fixed-point encoding error | `sin`, `cos`, `tan`, `cot`, `exp`, `sinh`, `cosh`, `sigmoid`, `tanh`, `inv`, `softmax`, `polynomial` | All listed except `sigmoid`, `tanh` |
| `"auto"` | Decor on ring shares; error-matched Chebyshev on field shares | `sigmoid`, `tanh` | `sigmoid`, `tanh` |
| `"chebyshev"` | Degree-`degree` Chebyshev interpolant via Clenshaw's recurrence | The 12 named functions, `softmax` (its exp), `approx` | `log`, `erf` |
| `"fourier"` | Degree-`degree` Fourier series via Decor's trig decomposition | The 12 named functions, `approx` | — |
| `"taylor"` | Degree-`degree` Taylor polynomial around the interval center via Decor | The 12 named functions | — |

*(The 12 named functions are `exp`, `sigmoid`, `tanh`, `sin`, `cos`, `tan`, `cot`, `sinh`, `cosh`, `log`, `inv`, and `erf`.)*

**Choosing an interval for `"chebyshev"`, `"fourier"`, and `"taylor"`:**

- **`"auto"`:** On ring shares, runs Decor. On field shares, runs the Chebyshev interpolant chosen by `auto_degree` (at $F = 64$ on narrow intervals where Decor's bound is below double-precision noise, targets $2^{-44}$ plus Clenshaw rounding).
- **`"chebyshev"` and `"fourier"`:** Share the default intervals listed below. Those defaults suit Chebyshev; for Fourier, choose a periodic-friendly interval, because non-periodic targets exhibit Gibbs ringing ($\approx 9\%$ of the jump at endpoints, e.g., `inv` on `(0.5, 8)` yields `0.97` at `0.5`).
- **`"taylor"`:** Takes **no default interval** and raises `ValueError` if omitted. Taylor polynomials are accurate only well inside their radius of convergence around the interval center (`sigmoid`'s converges within $\pi$ and `tanh`'s within $\pi/2$; degree-8 Taylor for `sigmoid` on `(-10, 10)` gives `-1918` at `10`).

## Intervals, clipping and admissibility

### Default intervals

Decor's `sin`, `cos`, `tan`, and `cot` accept any input (away from poles for `tan`/`cot`), and Decor's `inv` accepts any admissible divisor ($2^{-(F-12)} \le \lvert x \rvert \le 2^{K-F-2}$). Other functions operate on $[a, b]$:

| Function | Decor / `"auto"` ($F = 32$) | Decor / `"auto"` ($F = 64$) | Chebyshev / Fourier |
|---|---|---|---|
| `exp` | `(-8, 8)` | `(-20, 20)` | `(-8, 8)` |
| `sigmoid` | `(-10, 10)` | `(-15, 15)` | `(-10, 10)` |
| `tanh` | `(-5, 5)` | `(-8, 8)` | `(-5, 5)` |
| `sinh`, `cosh` | `(-5, 5)` | `(-8, 8)` | `(-5, 5)` |
| `sin`, `cos` | Any input | Any input | $(-\pi, \pi)$ |
| `tan` | Any input (off poles) | Any input (off poles) | `(-1.2, 1.2)` |
| `cot` | Any input (off poles) | Any input (off poles) | `(0.4, 2.7)` |
| `inv` | Any admissible divisor | Any admissible divisor | `(0.5, 8)` |
| `log` | — | — | `(0.5, 8)` |
| `erf` | — | — | `(-4, 4)` |

### Inputs outside the interval

When `clip=False`, out-of-range inputs behave differently by method:

- **Decor & Taylor:** Secure types wrap modulo the decomposition period $p \approx b - a$, returning $f(x - kp)$ (e.g., `sigmoid(10.5)` on `(-10, 10)` yields $7.5 \times 10^{-5}$). Plaintext types and plaintext `MPP` partitions return $f(x)$.
- **Chebyshev:** Extrapolates the polynomial outside $[a, b]$ (e.g., `erf` on `(-4, 4)` yields `-43` at `5`).
- **Fourier:** Repeats periodically with period $b - a$.
- **`"auto"`:** Behaves like Decor on ring shares and like Chebyshev on field shares.

Pass `clip=True` to clamp inputs to $[a, b]$ before evaluation so all types agree. Clipping costs one comparison and one multiplication (9 rounds on the ring, 12 on the field).

### Admissibility checks

Before any communication, every party validates the public parameters (`func`, `interval`, `degree`, `tolerance`) and raises `ValueError` on invalid settings. Note that these checks verify fixed-point range bounds, not distance from $f$ (so Taylor or Fourier on a poorly chosen interval will not be rejected):

- **Decor and `"auto"` (both moduli):** Every encoded intermediate value must fit in the fixed-point range; `sigmoid` and `tanh` denominators must stay above the minimum divisor; and `decor_error_bound(func, interval)` must not exceed `tolerance * max(1, max |f|)` (default `DECOR_TOLERANCE` $= 2^{-(F/2 - 4)}$, or $2^{-12}$ at $F = 32$).
- **Chebyshev:** Clenshaw intermediates $2 \sum_k (k + 1)\lvert c_k \rvert$ must fit in the fixed-point range.
- **Fourier:** The sum of coefficients must fit in range.

At $F = 32$, the widest symmetric intervals admitted by Decor are roughly $b < 14.3$ (`exp`), $b < 11.1$ (`sinh`, `cosh`), $b \lesssim 12.3$ (`sigmoid`), and $b \lesssim 6.5$ (`tanh`). See [Troubleshooting](../deployment/troubleshooting.md#a-nonlinear-function-refuses-an-interval-or-a-degree) for error messages.

## Precision

Decor's error comes from fixed-point encoding ($2^{-F}$) and double-precision term evaluation ($2^{-52}$ of term magnitude). It depends on $F$ and the interval width, not on a polynomial degree. At $F = 32$, encoding error dominates; at $F = 64$, double precision dominates, so the 256-bit build gains 4–6 decimal digits rather than 9.

| Build (`MPC_INT_SIZE`) | Fractional bits ($F$) | Field / ring bits ($L$) |
|---|---|---|
| `128` | `32` | `127` |
| `192` *(default)* | `32` | `174` |
| `256` | `64` | `251` |

**Absolute error on default intervals** (at $F = 32$: max measured error vs. double precision over 400–1,000 random points alongside worst-case admissibility bounds `decor_error_bound` / `trig_error_bound`; at $F = 64$: worst-case bounds on the $F = 64$ default intervals):

| Function | $F = 32$ interval | $F = 32$ measured | $F = 32$ bound | $F = 64$ interval | $F = 64$ bound |
|---|---|---|---|---|---|
| `sin`, `cos` | $\lvert x \rvert \le 100$ | $2 \times 10^{-9}$ – $1.2 \times 10^{-8}$ | $3.9 \times 10^{-8}$ | $\lvert x \rvert \le 100$ | $2.5 \times 10^{-14}$ |
| `exp` | `(-8, 8)` | $3.5 \times 10^{-5}$ | $4.9 \times 10^{-5}$ | `(-20, 20)` | $1.7 \times 10^{-5}$ |
| `sigmoid` | `(-10, 10)` | $5.3 \times 10^{-6}$ | $2.6 \times 10^{-5}$ | `(-15, 15)` | $1.5 \times 10^{-9}$ |
| `tanh` | `(-5, 5)` | $4.3 \times 10^{-6}$ | $1.3 \times 10^{-5}$ | `(-8, 8)` | $2.0 \times 10^{-9}$ |
| `sinh`, `cosh` | `(-5, 5)` | $1.6 \times 10^{-6}$ | $5.3 \times 10^{-6}$ | `(-8, 8)` | $2.9 \times 10^{-6}$ |

- **Keep intervals tight:** Errors are absolute across the whole interval because dealer terms scale with the function's maximum on $[a, b]$. For `exp`, error scales with $e^b$, not $e^x$: on `(-8, 8)`, $e^{-7.9}$ carries the same $3.4 \times 10^{-5}$ absolute error as $e^{7.9}$ (9% relative error).
- **`sinh` and `cosh`:** Lose extra precision on wide intervals because addition-theorem terms grow as $\cosh(2b)\cosh(b)$ before canceling.
- **256-bit bounds on $F = 32$ intervals:** Evaluating on the narrower $F = 32$ intervals at $F = 64$ gives bounds of $4 \times 10^{-11}$ (`exp`), $10^{-11}$ (`sigmoid`), $5 \times 10^{-12}$ (`tanh`), and $4 \times 10^{-10}$ (`sinh`, `cosh`).
- **Approximation methods:** Chebyshev adds interpolation error (e.g., $\approx 2 \times 10^{-4}$ for degree-20 `erf` on `(-4, 4)`) and cannot track functions with many oscillations on the interval.

## Cost

Measured per call on 1,000 elements with 3 parties on one machine (release build, 192-bit shares; see [Benchmarks](../developers/testing.md#benchmarks)):

| Function / Method | Rounds (ring) | Rounds (field) | Time (ring) | Time (field) |
|---|---|---|---|---|
| `sin`, `cos` | 3 | 3 | 1.0–1.1 ms | 1.2–1.3 ms |
| `exp` on `(-8, 8)` | 10 | 10 | 2.1 ms | 2.3 ms |
| `sinh`, `cosh` on `(-5, 5)` | 10 | 10 | 2.6–2.9 ms | 2.6–2.9 ms |
| `polynomial`, degree 3 | 10 | 10 | 2.7 ms | 3.1 ms |
| `sigmoid`, `tanh` (`"decor"`) | 51 | 121 | 12 ms | 427 ms |
| `sigmoid`, `tanh` (`"auto"` default) | 51 | 72 / 80 | 12 ms | 14.5 ms / 16.3 ms |
| `tan`, `cot` | 54 | 113 | 13–19 ms | 418–421 ms |
| Chebyshev, degree $d$ (Clenshaw) | $2d + 2$ | $2d + 2$ | 3.9 ms ($d = 10$) | 4.7 ms ($d = 10$) |
| Chebyshev `sigmoid`, degree 40 on `(-10, 10)` | 82 | 82 | 13.7 ms | 16.7 ms |
| Chebyshev `tanh`, degree 44 on `(-5, 5)` | 90 | 90 | 15.2 ms | 18.1 ms |

On one machine, round counts barely show; over a network with latency, rounds dominate runtime.

**Accuracy vs. speed trade-offs:**

- On `(-10, 10)`, Decor's `sigmoid` achieves $5.3 \times 10^{-6}$ measured error, compared to $1.8 \times 10^{-3}$ for degree-20 Chebyshev and $1.7 \times 10^{-2}$ for degree-10 on `(-8, 8)`.
- To match Decor's accuracy, Chebyshev needs degree 40 (`sigmoid`, $3.9 \times 10^{-6}$) or 44 (`tanh`). At equal accuracy, Chebyshev takes ~4% of Decor's time on the field, while Decor takes 78–86% of Chebyshev's time on the ring.
- `"auto"` matches Decor's *error bound* on the field (degrees 35 and 39, measured errors $8.8 \times 10^{-6}$ and $5.1 \times 10^{-6}$) in ~3.5% of Decor's field time.

## Ring or field

Every nonlinear function works on both the default ring $\mathbb{Z}_{2^L}$ and the prime field (`--use-field`) within the error bounds above:

- **`exp`, `sinh`, `cosh`, `sin`, `cos`, `polynomial`:** Same cost on both moduli.
- **Dividing functions (`sigmoid`, `tanh`, `tan`, `cot`, `inv`, `softmax`):** Use Decor's division on the ring and field division on the field (~35× slower). That is why `"auto"` switches `sigmoid` and `tanh` to Chebyshev on the field (72 and 80 rounds vs. Decor's 121).
- **Comparisons (`clip=True`, `softmax` max, comparison-based activations):** Roughly 35× faster on the ring.

## Secure types

| Type | Evaluation behaviour |
|---|---|
| `float`, `list`, `ndarray` | Plaintext double precision |
| `Sharetensor` | Runs the chosen method's MPC protocol |
| Public `Sharetensor` (after `publish`) | Runs in plaintext at each compute party; result stays public |
| `MPP` | Locally in the clear if all compute parties hold plaintext (1 agreement round); otherwise via MPC (`via_mpc`) |
| `MPA` | Always via MPC (no local shortcut on additive shares) |
| `MPU` | Delegates to its underlying `MPP` or `MPA` |
| `Ciphertensor` | Via MPC, once per compute party's ciphertexts |

*(Without `clip=True`, `"chebyshev"` evaluates Clenshaw's recurrence directly in the input's arithmetic, such as homomorphically on encrypted `MPP` partitions. `"auto"` evaluates `MPP`, `MPA`, `MPU`, and `Ciphertensor` via MPC, except plaintext `MPP`s, using Decor on the ring and Chebyshev on `--use-field`.)*

## In the machine-learning library

Neural-network activations, `Dense` layers, and `LogReg` accept `method` (`"decor"` or `"chebyshev"`):

- **Activations and `Dense`:** Default to `"chebyshev"`. Pass `method="decor"` for fixed-point-exact activations (`sin` and `cos` accept any input).
- **Binary `LogReg` (and GWAS):** Selects per call via `LogReg.method_for`: `"decor"` on ring `Sharetensor`s (when Decor admits the interval), and `"chebyshev"` on field `Sharetensor`s, plaintext, and multiparty types.
- **Multinomial `LogReg`:** Defaults to `"decor"`, which is faster for `softmax` on both moduli.
- **Cross-entropy losses:** Do not take `method`; their `log` refines a Chebyshev start via Decor's `exp`, and derivatives use the modulus's native division.

See [Machine learning](learn.md) for details. Benchmark training times on `Sharetensor`s (3 parties, local):

| Model | Decor (field) | Chebyshev (field) | Decor (ring) | Chebyshev (ring) |
|---|---|---|---|---|
| Neural net, 64 × 8 (`tanh` 16 + `sigmoid`, BCE, 2 epochs) | 1.27 s | 0.38 s | 0.053 s | 0.048 s |
| GWAS logistic, 64 × 3 SNPs (binary `LogReg`/SNP, 10 epochs) | 1.82 s | 0.53 s | 0.14 s | 0.16 s |
| Multinomial `LogReg`, 256 × 8, 3 classes (5 epochs) | 1.12 s | 1.16 s | 0.065 s | 0.135 s |

## The Decor package

_Defined in `stdlib/sequre/decor/`_

Low-level Decor protocols for direct use on fixed-point `Sharetensor`s (all refuse to run inside `mpc.delayed_truncation()`):

| Function | Description |
|---|---|
| `via_decor(mpc, x, func, interval=(0, 0), coeffs=[], clip=False, tolerance=DECOR_TOLERANCE)` | Evaluate `exp`, `sinh`, `cosh`, `sigmoid`, `tanh`, or a polynomial (`coeffs`, constant term first) on an interval; or `sin`, `cos`, `tan`, `cot` on any input |
| `via_decor_trig(mpc, x, func)` | Evaluate `sin`, `cos`, `tan`, or `cot` on any radian input |
| `via_decor_sincos(mpc, x, scale=1.0)` | Compute both `sin` and `cos` from one opening (`scale` multiplies `x` inside the protocol) |
| `via_decor_sinhcosh(mpc, x, interval, tolerance=DECOR_TOLERANCE)` | Compute both `sinh` and `cosh` from one opening |
| `decor_div(mpc, x, y, niter=DECOR_DIV_DEFAULT_NITER, sign_check=True)` | Decor division on the ring (Goldschmidt, 4 iters at $F=32$, 5 at $F=64$; `sign_check=False` if positive) or field division on the field. Divisors: $2^{-(F-12)} \le \lvert y \rvert \le 2^{K-F-2}$ |
| `decor_mul_inv(mpc, b, niter=DECOR_DIV_DEFAULT_NITER, sign_check=True)` | Decor multiplicative inverse ($1 / b$) under the same rules as `decor_div` |
| `decor_gt(mpc, x, y)` | Fast $[x > y]$ using $F + 1$ bits on the ring (only valid when $\lvert x - y \rvert < 1$, for Decor's internal select; full field comparison on the field) |
| `ring_gt(mpc, x, y, bits)` | $[x > y]$ over the ring's low `bits` bits (valid while $\lvert x - y \rvert < 2^{\text{bits}-1}$ raw units; `bits = K + 1` covers any two fixed-point values). Ignores `bits` on the field |
| `via_fourier(mpc, x, op, interval, degree, node_count=1000)` | Degree-`degree` Fourier series of plaintext `op` via Decor's trig decomposition |
| `via_taylor(mpc, x, func, interval, degree, evaluation="decor", tolerance=DECOR_TOLERANCE)` | Taylor polynomial around the interval center via Decor (`"naive"` uses secure powers, rejecting out-of-range powers or error above `tolerance`) |
| `decor_error_bound(func, interval=(0, 0), coeffs=[])` | Worst-case error bound used by admissibility checks |
| `trig_error_bound(x)` | Worst-case trigonometric error bound used by admissibility checks |
| `modulo_float(mpc, x, period)` | Reduce ring share `x` modulo public `period` share-by-share (valid up to $< n_{cp}$ periods, for periodic functions only) |
