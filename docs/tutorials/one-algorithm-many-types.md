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

The three outputs match up to the precision of each arithmetic model (fixed point on shares at $\approx 10^{-10}$, approximate CKKS encryption on `MPU` at $\approx 10^{-5}$). Here is the start of their first rows from one run (values are random, so your numbers will differ):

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

## Development workflow

Because the same function runs on all three types, you can build and verify secure algorithms incrementally:

1. **Validate the math on plaintext.** Fast to run and easy to inspect.
2. **Switch the input to `Sharetensor`.** Check the result against step 1.
3. **Switch to `MPU`** when data is distributed across parties or matrices are large.
4. **Set an accuracy tolerance.** Encrypted results are approximate; verify that CKKS noise stays within acceptable bounds.

If step 2 or 3 diverges from step 1, add [`@debug`](../guides/debugging.md) to the function. It executes a plaintext copy alongside the secure computation and identifies the first statement where they diverge.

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
