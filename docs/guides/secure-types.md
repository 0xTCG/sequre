# Secure types

This guide shows how to create, use and convert Sequre's secure types: `Sharetensor` for secret shares, and Shechi's
`MPU`, `MPP`, `MPA` and `Ciphertensor` for distributed and encrypted data. For the idea behind them, read
[Core concepts](../getting-started/core-concepts.md#secure-types) first.

## Choosing

- Use **`Sharetensor`** when the whole dataset can be secret-shared: small and medium data, exact fixed-point
  results, logic with many comparisons or divisions.
- Use **`MPU`** when each party brings its own records, or when the linear algebra is large.
- Use **`MPP`**, **`MPA`** or **`Ciphertensor`** directly only for a method the higher type does not offer.

Whatever you choose, every party makes every call, the trusted dealer included.

## `Sharetensor`

```python
from sequre import Sharetensor

x = Sharetensor.enc(mpc, [1.5, -2.25, 3.0])                            # the dealer's copy is shared
y = Sharetensor.enc(mpc, my_values, 1, mpc.default_mpc_modulus)        # CP1's values are shared
z = Sharetensor.collective_load(mpc, path, rows, cols, binary=True, dtype=float)   # a file at every compute party
```

Floats are shared as fixed-point numbers and integers as integers. Inside a `@sequre` function all the usual
operators work, on scalars, vectors and matrices:

| Operation | Notes |
|---|---|
| `a + b`, `a - b`, `-a` | Local |
| `a * b`, `a @ b`, `a.dot(mpc, b)` | Truncated automatically on fixed point |
| `a / b`, `a ** n` | |
| `a > b`, `a < b`, `a == b`, `a != b` | Return integer shares of 1 and 0 |
| `a[i]`, `a[i] = v`, `a.T`, `a.sum(axis)`, `a.reshape(shape)` | Local |

Either operand may be a public number or array. See the [Sharetensor reference](../api/sharetensor.md) for the full
list and for what each comparison guarantees.

## `MPU`

An `MPU` is one tensor spread over the compute parties. It has two modes.

```python
from sequre.types.multiparty_union import MPU

X = MPU(mpc, my_rows, "partition")    # each compute party passes its own rows
w = MPU(mpc, my_share, "additive")    # each compute party passes a share; the value is their sum
X = MPU.collective_load(mpc, path, rows, cols, binary=True, dtype=float, collective_type="partition")
```

The dealer passes zeros of the shape a compute party would pass.

**Partition mode** suits records that each party owns. Partitions may differ in size, and a party may hold none.
A party's partition stays in the clear at that party until an operation needs it encrypted.

**Additive mode** suits values that belong to no single party, such as model weights or the result of a sum over
all parties.

Most operators work as on a `Sharetensor`:

```python
c = a + b            # element-wise
c = a @ b            # matrix product
mask = a > 0.5       # comparison with a public number
row = a[i]           # indexing and slicing
```

Four key behaviours to keep in mind:

- **Comparisons and division take a public number.** `a > 0.5` and `a / 2.0` work; comparing or dividing two `MPU`s
  does not, and there is no `==`. To compare two tensors, compare their difference with zero: `(a - b) > 0`.

- **Some results change mode.** A sum across the partitions (`X.sum(0)`) and the product `X.T @ X` add up one
  contribution per party, so they come back in additive mode. A sum within the partitions (`X.sum(1)`) stays in
  partition mode.
- **Comparisons may run in MPC.** While every party holds its partition in the clear, each compares its own rows
  locally. Once the data is encrypted, the comparison switches to MPC and back. You write `a > 0.5` either way.
- **`reveal` or `reveal_local`.** `X.reveal(mpc)` gives every compute party the whole tensor. `X.reveal_local()` gives
  each compute party its own partition, or its own share. An additive tensor that exists only as an encrypted sum,
  as after additive arithmetic or a switch, has no shares: `reveal_local` then gives every compute party the value.

The [MPU reference](../api/mpu.md) lists every method.

## `MPP` and `MPA`

These are the two forms inside an `MPU`: `MPP` (*multiparty partition*) for partition mode and `MPA` (*multiparty
aggregate*) for additive mode. You can construct them directly, and `mpu.is_mpp()` and `mpu.is_mpa()` tell which
one an `MPU` holds.

```python
from sequre.types.multiparty_partition import MPP
from sequre.types.multiparty_aggregate import MPA

P = MPP(mpc, my_rows)
A = MPA(mpc, my_share)
```

Use `MPP` or `MPA` directly when you need type-specific methods that `MPU` does not expose—for example, `MPP.join()` to gather all partitions into one encryption, or `MPA.aggregate()` to sum shares under encryption. See the [MPP](../api/mpp.md) and [MPA](../api/mpa.md) references.

## `Ciphertensor`

A `Ciphertensor` is a tensor of CKKS ciphertexts held by one party. It is what an `MPP` or `MPA` holds once its data
is encrypted.

```python
from sequre.lattiseq.ckks import Ciphertext
from sequre.types.ciphertensor import Ciphertensor

ct = Ciphertensor[Ciphertext].enc(mpc, my_array)     # encrypt under the collective public key
total = ct_a + ct_b                                  # ciphertext arithmetic
scaled = ct_a * plain_array                          # a plaintext operand is much cheaper than a ciphertext one
```

A `Ciphertensor` has no comparisons of its own; compare through [`via_mpc`](#converting).

Two properties set it apart from the other types:

- **Packing.** A ciphertext holds thousands of numbers (8192 with the default parameters), and one operation acts
  on all of them. A matrix is packed by rows, by columns or by diagonals; `Ciphertensor.enc` picks rows or columns
  from the shape, and the matrix product picks the cheapest kernel for the operands' layouts.
- **A depth limit.** Each multiplication uses up one *level* of a ciphertext. When the levels run out, the compute
  parties refresh the ciphertext together. That happens automatically, which is why even this "local" type needs
  every party to make every call.

See the [Ciphertensor reference](../api/ciphertensor.md), and [Ciphertensor internals](../developers/ciphertensor-internals.md)
for layouts, kernels and the cost model.

## Converting

Run part of a computation on shares, then come back, with `via_mpc`:

```python
u = cov.via_mpc(lambda shares: eigen_decomp(mpc, shares)[0])
```

`via_mpc` exists on `MPU`, `MPP` and `MPA`, and on `Ciphertensor`, which also takes `mpc` and the shape type of the
result: `ct.via_mpc(mpc, fn, S=Tuple[int, int])` for a matrix. It converts the value to a `Sharetensor`, calls your
function and converts the result back.
[MPC and MHE switching](switching.md) covers explicit switching along with the automatic switches Sequre inserts.
