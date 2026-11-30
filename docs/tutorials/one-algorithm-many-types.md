# 2. One algorithm, many secure types

You write an algorithm once, and it runs on plaintext arrays, on secret shares and on Shechi's encrypted tensors
without a change. This tutorial runs one function on all three and compares the results.

## The algorithm

Pairwise squared distances between the rows of a matrix, from `examples/one_algorithm_many_types.codon`:

```python
--8<-- "examples/one_algorithm_many_types.codon:l2"
```

Nothing in it names a type. `*`, `@`, `+`, unary `-` and `.T` exist on every tensor Sequre knows, and each runs the
protocol that fits whatever arrives.

## Three runs

**Plaintext.** With an `ndarray`, the function is ordinary arithmetic. This is your reference result:

```python
--8<-- "examples/one_algorithm_many_types.codon:plain"
```

**Secret shares.** Share the same data, call the same function:

```python
--8<-- "examples/one_algorithm_many_types.codon:shares"
```

**Encrypted and distributed.** Give each compute party its own rows and wrap them in an `MPU`. The dealer holds
zeros. Again the same function:

```python
--8<-- "examples/one_algorithm_many_types.codon:mpu"
```

Run it. There is no `--skip-mhe-setup` this time: an `MPU` needs the encryption keys, and making them adds about
ten seconds at the start.

```bash
sequre -release examples/one_algorithm_many_types.codon --local
```

The three tables agree. Here is the start of their first rows from one run (the data is random, so your numbers
differ):

```
[ndarray]       0.0000e+00    1.0514e+00    9.0278e-01
[Sharetensor]   2.3283e-10    1.0514e+00    9.0278e-01
[MPU]           1.5022e-05    1.0514e+00    9.0280e-01
```

The small differences are the two kinds of secure arithmetic showing through: fixed point on shares (about
$10^{-10}$ here) and approximate encryption in the `MPU` (about $10^{-5}$).

## What runs underneath

| Input | `+` and `-` | `*` and `@` |
|---|---|---|
| `ndarray` | Plain arithmetic | Plain arithmetic |
| `Sharetensor` | Local, on shares | A protocol among the parties, with the dealer's random values |
| `MPU` | Local, on each party's data or ciphertexts | Local work at each party where the product stays within its rows; encryption or MPC where it crosses the parties |

For an `MPU` the route is chosen for you, from how the operands are held and laid out.
[MPC and MHE switching](../guides/switching.md) explains when a switch happens and how to ask for one.

## A way of working

This property gives you a routine for building any secure computation:

1. **Get the math right on plaintext.** Fast to run, easy to inspect.
2. **Switch the input to `Sharetensor`.** Check the result against step 1.
3. **Switch to `MPU`** when the data is spread across the parties or large.
4. **Settle the tolerance.** Encrypted results are approximate; decide how close is close enough.

When step 2 or 3 does not match step 1, put [`@debug`](../guides/debugging.md) on the function. It runs the plaintext
version beside the secure one and names the first statement where they part ways.

## Generic classes

The library is built the same way. `LinReg[T]`, `LogReg[T]` and the neural network `Sequential` take the tensor
type as a parameter, so one model class trains on plaintext, on shares and on encrypted data:

```python
plain_model  = LinReg(initial_weights).fit(mpc, X=raw_X, y=raw_y, step=0.01, epochs=3)
secure_model = LinReg(secure_weights).fit(mpc, X=X, y=y, step=0.01, epochs=3)
```

The next tutorial trains exactly this pair.

## Next

[Tutorial 3](distributed-data.md): data that lives at the parties, with Shechi's `MPU`.
