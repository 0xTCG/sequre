# MPU — Multiparty Union

_Defined in `stdlib/sequre/types/multiparty_union.codon`_

`MPU[S, dtype]` is Shechi's highest-level distributed tensor type. It wraps either an [MPP](mpp.md) (horizontally partitioned rows) or an [MPA](mpa.md) (additive shares) and dispatches operations based on how the data is distributed.

## Construction

```python
from sequre.types.multiparty_union import MPU

# Partition mode: each compute party owns a block of rows
mpu = MPU(mpc, my_local_rows, "partition")

# Additive mode: each compute party holds an additive share
mpu = MPU(mpc, my_share, "additive")
```

## Type parameters

| Parameter | Description |
|---|---|
| `S` | Shape type (e.g., `Tuple[int]` for 1-D, `Tuple[int, int]` for 2-D) |
| `dtype` | Element type (typically `float`) |

## Factory methods

| Method | Description |
|---|---|
| `MPU.partition(mpc, data)` | Create a horizontally partitioned `MPU` |
| `MPU.additive(mpc, data)` | Create an additively shared `MPU` |
| `MPU.rand(shape, distribution, mpc, collective_type)` | Create a random `MPU` with the given collective type |
| `MPU.enc(mpc, data)` | Encrypt data with specified partition ratios |

## Properties and state queries

| Property / Method | Type | Description |
|---|---|---|
| `.shape` | `S` | Logical shape across all parties |
| `.cohort_shape` | `S` | Alias for distributed shape |
| `.partition_shape` | `S` | Shape of local partition |
| `.shape_local` | `S` | Local shape (`MPA`) or partition shape (`MPP`) |
| `.ndim` | `int` | Number of dimensions |
| `.mpc` | `MPCEnv` | Associated MPC environment |
| `.T` | `MPU` | Transpose |
| `.I` | `MPU` | Identity matrix |
| `.is_mpp()` | `bool` | `True` if backed by `MPP` |
| `.is_mpa()` | `bool` | `True` if backed by `MPA` |
| `.is_valid()` | `bool` | `True` if exactly one of `MPP`/`MPA` is set |
| `.is_empty()` | `bool` | `True` if empty |

## Operators

All standard arithmetic and comparison operators dispatch to the underlying `MPP` or `MPA`:

| Operator | Description |
|---|---|
| `a + b`, `a - b` | Element-wise addition/subtraction with an `MPU`, scalar, or `ndarray` (see [Adding additive and partition mode](#adding-additive-and-partition-mode)) |
| `a * b` | Element-wise multiplication |
| `a @ b` | Matrix multiplication (see [Matrix products](#matrix-products)) |
| `a / b` | Division by a scalar |
| `a ** n` | Integer exponentiation (`MPA ** n` on value in additive mode; per-partition power in partition mode) |
| `-a` | Negation |
| `a > b`, `a < b` | Comparison against a scalar (see [Comparisons](#comparisons)) |
| `a[i]`, `a[i] = v` | Indexing and slicing (see [Indexing and assignment](#indexing-and-assignment)) |

### Adding additive and partition mode

You can add or subtract an additive-mode `MPU` and a partition-mode `MPU` directly:

- Each compute party adds its partition into its own share.
- **Representation:** Computation stays in the clear if every share and partition is in the clear. Otherwise, shares are encrypted in a single layout: the layout of any shares held only encrypted, or else the layout of the encrypted partitions.
- **Aggregate-only additive operand:** If the additive `MPU` holds only its aggregate, every partition is added to the aggregate across all parties (the result remains aggregate-only).
- **Layout conversion:** Any partition in a different layout is converted on the fly (one masked move per value). Diagonal-encoded storage raises `NotImplementedError` at every compute party.
- **Metadata:** The result retains only what the addition updated; any cached aggregate or backup encryption alongside plaintext shares is dropped (call `aggregate()` to rebuild if needed).

### Matrix products

- **Additive mode:** Dispatches to [`MPA @ b`](mpa.md#operators).
- **Partition mode:** `A.T @ B` produces additive shares (each compute party multiplies its own rows of both operands). `A.T @ B.T` (computed as `(B @ A).T`) and all other combinations dispatch to [`MPP` matrix products](mpp.md#matrix-products), switching through MPC when products cross partitions.

### Comparisons

`a > b` and `a < b` compare against public scalars:

- If the `MPU` is in partition mode and every compute party holds its data in the clear, each owner compares locally.
- Otherwise, the comparison runs securely in MPC (see [Automatic switching](../guides/switching.md#automatic-switching)).

### Indexing and assignment

Indexing and slicing follow [`MPP`](mpp.md#indexing-and-assignment) or [`MPA`](mpa.md#indexing-and-assignment) semantics:

- In additive mode, assigning an encrypted value (e.g., `v[0] += s` with an encrypted `s`) leaves the `MPU`'s share encrypted.
- You cannot assign a partition-mode value into an additive `MPU`, or vice versa.

## Methods

| Method | Description |
|---|---|
| `.reveal()` | Reveal the full tensor to all compute parties |
| `.reveal_local()` | Reveal only this party's partition or share (call at every compute party) |
| `.encrypt()` | Encrypt plaintext data |
| `.level()` | Current HE noise-growth level |
| `.sum(axis)` | Sum along `axis` (see [Sums](#sums)) |
| `.dot(axis)` | Dot product along `axis` (`MPA.dot` in additive mode; `MPP.dot` in partition mode) |
| `.via_mpc(fn, *args)` | Run `fn` on secret shares and convert back (see [Switching to MPC](#switching-to-mpc)) |
| `.sign(*args)` | Secure sign function |
| `.expand_dims(axis=0)` | Insert a dimension |
| `.extend(other)` | Concatenate with a compatible `MPU` |
| `.pad_with_value(val, size, axis)` | Append `size` columns of `val` using the underlying `MPP`/`MPA` |
| `.erase_element(index)` | Remove element at `index` |
| `.filter(mask)` | Boolean mask filtering |
| `.hstack(other)` | Horizontal concatenation |
| `.astype(T)` | Cast to another `dtype` |
| `.to_fp()` | Convert to fixed-point representation |
| `.copy()` | Deep copy |
| `.zeros(...)` | Zero tensor (same shape or specified shape) |
| `.ones(...)` | Ones tensor (`MPA.ones()` on the hub's share in additive mode; per-partition ones in partition mode) |
| `.rand(distribution, ...)` | Random tensor |
| `.get_matmul_cost(other)` | Estimate matrix multiplication cost |
| `.getitem_local(index)` | Local indexing without communication |
| `.slice_local(i, ...)` | Local slicing |
| `.rotate_local(i, ...)` | Local rotation |

### Sums

Call `.sum(axis)` at every party; it takes one agreement round among the compute parties.

- **Additive mode:** Sums each party's share (`MPA.sum`).
- **Partition mode (within partitions:** `X.sum(1)`, `X.T.sum(0)`, or a held row): Returns an `MPP` column split with `X`'s ratios (a held row's sum stays with its holder).
- **Partition mode (across partitions:** `X.sum(0)`, `X.T.sum(1)`, or a column): Returns an additive-mode `MPU` whose shares are each compute party's partial sums. The shares remain in the clear if every partition is in the clear (empty partitions get zeros); otherwise they are encrypted at every party so shares are never mixed plain/encrypted.

### Switching to MPC

`via_mpc` executes a function through the [MPC layer](../guides/switching.md).

- **Additive mode:** Plaintext shares are shared directly. Otherwise, each party switches its own copy of the aggregate; every operation keeps aggregate copies identical (and one bootstrap serves all parties), so `via_mpc` and `to_sharetensor()` produce matching shares.

## See also

- [MPP](mpp.md) — Partitioned representation (`"partition"` mode)
- [MPA](mpa.md) — Additive share representation (`"additive"` mode)
- [MPC and MHE switching](../guides/switching.md) — How `via_mpc` works internally
