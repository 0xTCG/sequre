# Conditionals without `if`

A program cannot branch on a secret: which branch ran would give the secret away. This guide shows the pattern that
replaces `if` on secure values, and the built-in functions that already use it.

## The problem

This does not work when `x` or `y` is secure:

```python
if x > y:
    z = x
else:
    z = y
```

`x > y` is not `True` or `False` here. It is a *secret* 1 or 0, held as shares or ciphertexts like any other value.

## The pattern: compare, then select by arithmetic

Compute the comparison as a secret 0-or-1 *mask*, then use it as a number. This is `maximum` from Sequre's library
(`sequre.stdlib.builtin`):

```python
@sequre
def maximum(mpc, x, y):
    mask = ((x - y) > 0).astype(float)
    return x * mask - y * (mask - 1)
```

- Where `x > y`, the mask is 1 and the result is `x * 1 - y * 0 = x`.
- Elsewhere the mask is 0 and the result is `x * 0 - y * (-1) = y`.

Both products are always computed. No branch is taken, so nothing about the comparison leaks.

## More selections

**Clipping** builds two masks and combines them:

```python
@sequre
def clip(mpc, x, low, high):
    low_mask = (x < low).astype(float)
    high_mask = (x > high).astype(float)
    return x * (1 - (low_mask + high_mask)) + low_mask * low + high_mask * high
```

**Absolute value** turns the mask into a sign, +1 or -1:

```python
@sequre
def abs(mpc, x):
    return x * (((x > 0) * 2) - 1)
```

## Before you write your own

These are ready to import from `sequre.stdlib.builtin`: `sign`, `abs`, `maximum`, `minimum` and `clip`.
The neural-network activations `relu`, `leaky_relu`, `hardtanh` and `relu6` are built the same way.
See the [standard library reference](../api/stdlib.md).

## Things to keep in mind

**Masks are integers.** A comparison on shares returns integer shares of 1 and 0. Multiplying a fixed-point value by
a mask works as it is. Adding a mask to a fixed-point value does not: convert the mask first.

```python
@sequre
def clip_at_one(mpc, x):
    above = x > 1.0
    return x * (1 - above) + above.to_fp()     # without .to_fp(), the sum fails
```

`.astype(float)` in the library code above is for plaintext inputs, where a comparison gives booleans. On shares it
does nothing, and it keeps one function working on every type.

`sign` returns integer shares too, of +1 and -1. An integer share is revealed as an unsigned number, so convert
before you reveal: `sign(mpc, x).to_fp().reveal(mpc)`.

**Both sides always run.** A plaintext `if` skips the branch it does not take. Here both are computed, so an
expensive branch costs its full price whatever the condition.

**Comparisons are the expensive part.** On shares a comparison takes 8 rounds, against 3 for a product. On Shechi's
types a comparison of encrypted data switches to MPC and back. Count your comparisons, and reuse a mask instead of
computing it twice.

**An `MPU` compares with a public number only.** That is why the library code above compares a difference with zero,
`(x - y) > 0`, instead of writing `x > y`: the first form works on every type.

## Secret indices

Reading an array at a secret position is a selection among all its elements. `oblivious_get` in
`sequre.mpc.collections` reads a public array at secret indices without showing which element was read. Its cost
doubles with every bit of the index, so keep the index range small.

## Related

- [Tutorial 1](../tutorials/secure-functions.md) for comparisons and their cost.
- [MPC and MHE switching](switching.md) for how comparisons run on encrypted data.
