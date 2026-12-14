# 1. Secure functions and shares

In this tutorial you write functions that compute on secret-shared numbers: products, comparisons and a division, on
values that no party sees. It builds on [your first program](../getting-started/first-program.md).

## How additive shares work

A secret value $x$ is split into one share per compute party, so that the shares add up to it:

$$x = x_1 + x_2 + \cdots + x_n \pmod{m}$$

Each party holds one share. The shares are drawn at random, so fewer than all of them say nothing about $x$. The
modulus $m$ is $2^{174}$ by default.

Two properties govern MPC performance:

- **Adding is free.** Each party adds its own shares of $x$ and $y$ and holds a share of $x + y$. Nobody talks.
- **Multiplying needs the others.** The parties open masked versions of their inputs and correct the result with a
  random *Beaver triple* that the trusted dealer prepared. That costs messages, counted in *rounds*.

You never write these protocols. You write arithmetic, and Sequre runs the protocol behind each operator.

## A program on shares

`examples/fixed_point.codon` has one small function per operation:

```python title="examples/fixed_point.codon"
--8<-- "examples/fixed_point.codon"
```

Run it from a clone of the repository:

```bash
sequre examples/fixed_point.codon --local --skip-mhe-setup
```

Each compute party prints:

```
CP1:    product: [3.0, -9.0, 9.0, -0.0625]
CP1:    greater: [0.0, 0.0, 0.0, 1.0]
CP1:    differ: [1.0, 1.0, 0.0, 1.0]
CP1:    quotient: [0.75, -0.5625, 1.0, -0.25]
```

What to notice:

- **`@sequre` and `mpc`.** A function that touches secure values carries `@sequre` and takes the `mpc` environment
  first. The decorator is what turns `*`, `>`, `!=` and `/` into protocols.
- **Vectors at once.** Every operator works element by element on whole vectors and matrices. One protocol run
  handles all four numbers.
- **A comparison stays secret.** `x > y` does not return `True` or `False`. It returns *shares* of 1 and 0, which you
  can feed into more arithmetic or reveal.
- **`show` prints at the compute parties only** (`if mpc.pid:`). The dealer gets placeholders from `reveal`.

## Real numbers and integers

`Sharetensor.enc` looks at what you give it:

```python
prices = Sharetensor.enc(mpc, [1.5, -2.25, 3.0])   # floats: shared as fixed point
counts = Sharetensor.enc(mpc, [1, 2, 3])           # ints: shared as integers
```

Fixed-point values carry 32 fractional bits by default. After a product the result has twice as many, and Sequre
cuts it back for you: there is no truncation to call. Integer shares are exact and need none.

One caveat: an integer share is revealed as an unsigned number, so a negative integer comes out as a huge positive
one. Convert it first: `counts.to_fp().reveal(mpc)`.

Public numbers mix in freely:

```python
@sequre
def affine(mpc, x):
    return x * 2.0 + 1.0      # public factor and offset, secret x
```

!!! note "Masks are integers"
    A comparison returns integer shares. They multiply with fixed-point values as they are. To *add* one to a
    fixed-point value, convert it first: `x * (1 - above) + above.to_fp()`.
    [Conditionals without `if`](../guides/conditionals.md) builds on this.

## What each operation costs

Across a network, the rounds of communication decide how long a secure computation takes. These are the rounds per
call on the default build, measured with [`mpc.stats_log`](../guides/performance.md#measure-first), for vectors of
any length:

| Operation | Rounds |
|---|---|
| `x + y`, `x - y` | 0 |
| `x * 2.0` (public factor, fixed point) | 1 |
| `a * b` (integers) | 2 |
| `x * y` (fixed point) | 3 |
| `x == y`, `x != y` | 3 |
| `x > y`, `x < y` | 8 |
| `x / y` | 55 |

So prefer sums to products, products to comparisons, and comparisons to divisions; and when you divide by the same
secret twice, compute its inverse once.

## Revealing

`.reveal(mpc)` opens a value to the compute parties. Everything before it worked on shares; everything it returns is
in the clear. Reveal the answer you set out to compute, and nothing on the way to it.

## Next

[Tutorial 2](one-algorithm-many-types.md) runs one function, unchanged, on plaintext, on shares and on Shechi's
encrypted type.
