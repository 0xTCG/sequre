# Nonlinear functions

`sequre.stdlib.nonlinear` evaluates exponentials, sigmoids, trigonometric functions, logarithms, divisions and
softmax on secret data. One call works on plaintext values and on every secure type.

```python
from sequre.stdlib.nonlinear import sigmoid, exp, sin, log, softmax

y = sigmoid(mpc, x)                                   # the function itself, on (-10, 10)
y = sigmoid(mpc, x, interval=(-6.0, 6.0), clip=True)  # a narrower interval; inputs outside are clipped first
y = sin(mpc, x)                                       # any x
y = exp(mpc, x, method="chebyshev", degree=24)        # a degree-24 polynomial on (-8, 8)
y = log(mpc, x)                                       # a polynomial on (0.5, 8)
p = softmax(mpc, scores)                              # row by row
```

`x` can be a `float`, a list, an `ndarray`, a `Sharetensor`, an `MPU`, an `MPP`, an `MPA` or a `Ciphertensor`.
Every party makes the same call, the dealer included. `examples/nonlinear_functions.codon` runs sigmoid on three
types and by two methods, and sin, log and softmax on shares.

The functions are exp, sigmoid, tanh, sin, cos, tan, cot, sinh, cosh, log, inv and erf, plus `softmax`, `polynomial`
and `approx` for a function of your own.

## Two kinds of method

**Decor computes the function itself.** Secure multiplication works because the dealer prepares random values that
fit an identity of the product. Decor (*delegated computation on randomness*) does the same for any function with
an addition rule, such as $e^{u+v} = e^u e^v$ or $\sin(u+v) = \sin u \cos v + \cos u \sin v$. The parties open the
input under a random mask, evaluate the function on that public number, and combine the result with the dealer's
values. The only error is that of the fixed-point encoding, and the number of rounds does not depend on any degree.

**The polynomial methods approximate it.** They evaluate a polynomial or a series that is close to the function on
an interval. Their accuracy and cost depend on the degree you choose.

| Method | You get | Available for | Default for |
|---|---|---|---|
| `"decor"` | The function, up to fixed-point error | exp, sinh, cosh, sin, cos, tan, cot, sigmoid, tanh, inv, softmax, polynomials | All of these except sigmoid and tanh |
| `"auto"` | Decor on ring shares; on field shares a Chebyshev polynomial as accurate as Decor's error bound | sigmoid, tanh | sigmoid, tanh |
| `"chebyshev"` | The Chebyshev interpolant of a degree you pick (default 20) | The twelve functions, softmax's exponential, and any function of your own through `approx` | log, erf |
| `"fourier"` | A Fourier series of a degree you pick | The twelve functions, and `approx` | |
| `"taylor"` | The Taylor polynomial around the centre of an interval you must give | The twelve functions | |

Start with the default. Pick Chebyshev when you run on the field (`--use-field`), where Decor's division is slow,
or when a function has no Decor form (log, erf, your own).

## Intervals

Some functions take any input; the others are evaluated on an interval $[a, b]$ that you can set:

| Function | Default interval (Decor) |
|---|---|
| sin, cos, tan, cot | Any input (tan and cot away from their poles) |
| inv | Any divisor between about $10^{-6}$ and $10^{9}$ in magnitude |
| exp | (−8, 8) |
| sigmoid | (−10, 10) |
| tanh, sinh, cosh | (−5, 5) |
| log | (0.5, 8), by Chebyshev |
| erf | (−4, 4), by Chebyshev |

Two rules:

- **Choose the narrowest interval that holds your inputs.** The error is the same across the whole interval and
  grows with its width. For exp it is relative to $e^b$, the largest value on the interval, not to $e^x$.
- **Inputs outside the interval give wrong results, not errors.** What you get depends on the method. If inputs can
  leave the interval, pass `clip=True`: it clips them to the interval first, at the price of one comparison and one
  product.

Before any message is sent, every party checks the function, interval and degree. Parameters that cannot work raise
`ValueError` at every party; [Troubleshooting](../deployment/troubleshooting.md#a-nonlinear-function-refuses-an-interval-or-a-degree)
explains each message.

## Accuracy and cost at a glance

On the default build, for a call on 1,000 shared values with three parties on one machine:

| Call | Largest error | Rounds | Time |
|---|---|---|---|
| `sin`, `cos` | about $10^{-8}$ | 3 | 1 ms |
| `exp` on (−8, 8) | $3.5 \times 10^{-5}$ | 10 | 2 ms |
| `sigmoid`, `tanh` (default) | about $5 \times 10^{-6}$ | 51 | 12 ms |
| Chebyshev sigmoid, degree 20 | $1.8 \times 10^{-3}$ | 42 | |
| Chebyshev sigmoid, degree 40 | $3.9 \times 10^{-6}$ | 82 | 14 ms |

A Chebyshev polynomial of degree $d$ takes $2d + 2$ rounds. On one machine rounds barely show; across a network they
dominate. The [reference](../api/nonlinear.md#precision) has the full tables, for both moduli and both precisions.

## On Shechi's types

On `MPU`, `MPP`, `MPA` and `Ciphertensor`, a call with the default method switches to MPC, evaluates and switches
back. Two cases stay where they are: a partition-mode tensor that every party still holds in the clear is evaluated
by each party on its own rows, and the Chebyshev method without `clip` evaluates its polynomial with the type's own
arithmetic, under encryption if the data is encrypted. The call is the same in every case.

## In models

The neural-network layers, the activations and `LogReg` take a `method` argument and pass it to this API. See
[Machine learning](machine-learning.md#nonlinear-methods-in-models).

## Reference

[Nonlinear functions](../api/nonlinear.md): every signature, the admissibility checks, precision and cost in full,
and the lower-level Decor package.
