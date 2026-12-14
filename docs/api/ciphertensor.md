# Ciphertensor

_Defined in `stdlib/sequre/types/ciphertensor.codon`_

`Ciphertensor[ctype]` wraps a list of CKKS ciphertexts (or plaintexts) into a tensor with shape tracking, operator overloading, and encoding-aware matrix kernels.

## Type parameter

| Parameter | Typical value | Description |
|---|---|---|
| `ctype` | `Ciphertext` or `Plaintext` | Underlying CKKS data type from Lattiseq |

## Construction

Create `Ciphertensor` objects with the `.enc` factory methods:

```python
from sequre.lattiseq.ckks import Ciphertext
from sequre.types.ciphertensor import Ciphertensor

# Encrypt a 2-D ndarray (layout chosen from shape)
ct = Ciphertensor[Ciphertext].enc(mpc, my_array)

# Encrypt with explicit diagonal encoding
ct = Ciphertensor[Ciphertext].enc(mpc, my_array, encoding=ENC_DIAG)

# Encrypt row-wise with slot padding
ct = Ciphertensor[Ciphertext].enc_row_wise(mpc, my_array, padding=16)
```

### Factory methods

| Method | Description |
|---|---|
| `Ciphertensor.enc(mpc, data, padding=0, encoding="")` | Encrypt and encode private `data` into a `Ciphertensor` |
| `Ciphertensor.enc_public(mpc, data, padding=0, encoding="")` | Encode public `data` as noiseless trivial encryptions `(Encode(v), 0)` (no public-key encryption) |
| `Ciphertensor.enc_row_wise(mpc, data, padding=0)` | Encrypt in row-wise encoding |
| `Ciphertensor.enc_diag_wise(mpc, data, padding=0)` | Encrypt 2-D data in diagonal-contiguous encoding (tall matrices require `cols \| rows`) |
| `Ciphertensor.enc_replicate(mpc, value, shape)` | Create a `Ciphertensor` with a scalar replicated across `shape` |
| `Ciphertensor.enc_alpern(mpc, data)` | Encode 3-D arrays in Alpern order |
| `Ciphertensor.zeros(mpc, shape)` | Zero-initialized `Ciphertensor` |
| `Ciphertensor.placeholder(shape, slots)` | Uninitialized placeholder |
| `Ciphertensor.like(other)` | Empty `Ciphertensor` matching `other`'s metadata |

## Properties

| Property | Type | Description |
|---|---|---|
| `.shape` | `list[int]` | Logical tensor shape |
| `.slots` | `int` | CKKS slots per ciphertext |
| `.actual_shape` | `list[int]` | Physical shape after transposition and diagonal layout |
| `.cipher_shape` | `list[int]` | Shape in ciphertext counts (last axis packed by slots) |
| `.size` | `int` | Total element count |
| `.ndim` | `int` | Number of dimensions |
| `.T` | `Ciphertensor` | Lazy transpose (metadata flip only) |
| `.level()` | `int` | Current noise-growth level |

## Arithmetic

### Operators

| Operator | Description |
|---|---|
| `a + b` | Element-wise addition |
| `a - b` | Element-wise subtraction |
| `a * b` | Element-wise multiplication (with relinearization) |
| `a @ b` | Matrix multiplication (adaptive kernel selection) |
| `a ** n` | Exponentiation |
| `-a` | Negation |
| `a > b`, `a < b` | Comparisons inside a `@sequre` function |

### Functional arithmetic

These methods take `mpc` first and return a new `Ciphertensor`:

| Method | Description |
|---|---|
| `.neg(mpc)` | Element-wise negation |
| `.add(mpc, other)` | Element-wise addition |
| `.sub(mpc, other)` | Element-wise subtraction |
| `.mul(mpc, other, ...)` | Element-wise multiplication |
| `.pow(mpc, p)` | Element-wise exponentiation |

### In-place arithmetic

| Method | Description |
|---|---|
| `.iadd(mpc, other)` | In-place addition |
| `.isub(mpc, other)` | In-place subtraction |
| `.imul(mpc, other, no_refresh=False)` | In-place multiplication (with optional refresh suppression) |
| `.ipow(mpc, p)` | In-place exponentiation |
| `.ineg(mpc)` | In-place negation |
| `.irotate(mpc, step)` | In-place rotation along the last logical axis |

**Notes on arithmetic and rotation:**

- **Adding public values:** In `.add`, `.sub`, `.iadd`, and `.isub`, a public `other` (scalar, list, or array) is encoded directly at each ciphertext's level and scale. This avoids an extra rescale per ciphertext.
- **Rotation steps:** `.irotate(mpc, step)` computes `out[i] = in[(i + step) % n]` for any positive or negative `step` (including steps larger than `slots`). Tall or lazily transposed diagonal-encoded tensors raise `NotImplementedError`.

## Matrix and vector operations

| Method | Description |
|---|---|
| `.matmul(mpc, other)` | Matrix multiplication with adaptive MHE/MPC kernel selection |
| `.dot(mpc, other, axis)` | Dot product along `axis` |
| `.dot(mpc, axis)` | Self dot product along `axis` |
| `.aggregate(mpc)` | Sum all compute parties' tensors into a shared broadcast result |
| `.sum(mpc, axis)` | Sum reduction along `axis` |
| `.reduce_add(mpc, keep_dims=True)` | Sum all elements of a 1-D tensor |
| `.reduce_add_tiled(mpc, tile_size)` | Tiled sum reduction for 1-D/2-D tensors |

### Matrix products

`a @ b` (and `a.matmul(mpc, b)`) selects a matrix multiplication kernel from the operands' layouts and shapes. For `A` of shape `p × m`, `B` of shape `m × q`, and `S` slots per ciphertext:

| `A` layout | `B` layout | Kernel | Shape constraint |
|---|---|---|---|
| Row-wise | Row-wise | **M2** | Any |
| Row-wise | Column-wise | **M1** | Any |
| Column-wise | Column-wise | **M2** (on transposes) | Any |
| Column-wise | Row-wise (cipher or plain) | **TNT** (diagonal result) | $\max(p, q) + \min(p, q) - 1 \le S$, and $q \mid p$ if $q < p$ |
| Column-wise | Row-wise cipher (outside TNT) | **M2** (column-reading `A`) | Any |
| Row-wise | Diagonal-encoded | **M3** | See M3 constraints below |
| Diagonal-encoded | Diagonal-encoded | **M3** | See M3 constraints below |
| Diagonal-encoded | Non-diagonal | — | Not implemented |
| Column-wise | Diagonal-encoded | — | Not implemented |

**M3 shape constraints:**

- **Row-wise × Diagonal:** $\max(m, q) \le S$; $\max(m, q) + \min(m, q) - 1 \le S$ unless $m \mid S$; $q \mid m$ when $q < m$; and $m \mid q$ when $m < q$ for a lazily transposed `B`.
- **Diagonal × Diagonal:** Each of $p, m, q$ divides or is divisible by the others; $\max(p, m, q) \le S$; no tall `A` ($p > m > 1$) times wide `B` with $q < p$; and $2p \le S$ when `A` is wide and $q < p$.

**Multiplying by a plaintext `ndarray`:**

- When `B` is a plaintext `ndarray`, the cost estimator scores every eligible kernel and runs the cheapest:
    - **Row-wise `A`:** Considers M1, M2, M3 (encoding `B` diagonally), BSGS (for square `B` with $\le S/2$ rows), and **via-MPC** (when `mpc.allow_mpc_switch()` is active).
    - **Column-wise `A`:** Considers TNT and M2 on the transposes.
    - **Diagonal `A`:** Runs M3.
- `ndarray @ Ciphertensor` executes as `(b.T @ a.T).T`.
- Because routing depends only on public metadata (shapes, layouts, slots, and `mpc.default_allow_mpc_switch`), every party picks the same path. Call every product at **every** party, including the trusted dealer (it participates in via-MPC paths and otherwise receives a shape-matched placeholder).

## Encoding modes

A 2-D matrix uses one of three layouts. Unless you pass `encoding`, `Ciphertensor.enc` chooses row-wise or column-wise based on the shape (`rows <= cols` → row-wise):

| Mode | Constant | Description |
|---|---|---|
| Row-wise | `ENC_ROW` | Each ciphertext packs one row |
| Column-wise | `ENC_COL` | Each ciphertext packs one column |
| Diagonal | `ENC_DIAG` | Diagonal packing for matrix-vector products |

## Shape manipulation

| Method | Description |
|---|---|
| `.expand_dims(axis=0)` | Insert a dimension of size `1` |
| `.pad(mpc, new_size)` | Pad a 1-D tensor with zeros up to `new_size` |
| `.pad_with_value(val, size, axis, mpc)` | Append `size` rows (`axis=0`) or columns (`axis=1`) of `val` in the tensor's layout (2-D, non-diagonal) |
| `.resize(mpc, shape)` | Resize a 1-D tensor |
| `.concat(mpc, other, axis)` | Concatenate along `axis` (returns a new tensor) |
| `.iconcat(mpc, other, axis)` | In-place concatenation |
| `.extend(mpc, other)` | Extend 1-D or 2-D tensor with `other` |
| `.append(other)` | Append rows to a 2-D tensor |
| `.pop()` | Remove last row |
| `.filter(mask)` | Boolean mask filtering |
| `.replicate(mpc, new_size)` | Extend 1-D tensor by recursive patch copying |
| `.local_broadcast(mpc, target_shape)` | Broadcast locally to `target_shape` |

## Encoding and layout

| Method | Description |
|---|---|
| `.rotate(mpc, step)` | Rotate along the last logical axis (returns a new tensor; see `.irotate`) |
| `.shift(mpc, step)` | Shift 1-D tensor with zero fill and shape expansion |
| `.diagonal(idx)` | Extract diagonal `idx` from a diagonal-contiguous 2-D tensor |
| `.diagonal_contig(mpc)` | Convert to diagonal-contiguous encoding |
| `.diagonal_transpose(mpc)` | Transpose a diagonal-contiguous layout |
| `.mask(mpc, i)` | One-hot mask for element `i` of a 1-D tensor |
| `.getitemdup(mpc, i, new_size)` | Duplicate element `i` to fill `new_size` |
| `.actual_transpose(mpc)` | Materialize transpose (vs. lazy `.T`) |
| `.get_actual(mpc)` | Resolve pending transposition or diagonality |
| `.iget_actual(mpc)` | In-place `get_actual` |
| `.I(mpc)` | Identity matrix `Ciphertensor` (requires 2-D) |

## Conversion and decryption

| Method | Description |
|---|---|
| `.copy(shallow=False)` | Deep or shallow copy |
| `.astype(T)` | Type conversion (currently identity) |
| `.decrypt(mpc, source_pid=-2)` | Collective decryption to `Plaintext` |
| `.decode(mpc)` | Decode a `Plaintext` tensor to `ndarray` |
| `.reveal(mpc, source_pid=-2)` | Decrypt and decode in one step |
| `.via_mpc(mpc, fn, *args, mirrored=False, agree_with_cp0=True)` | Run `fn` on secret shares and convert back (see [Switching to MPC](#switching-to-mpc)) |

**`source_pid` modes for `.decrypt` and `.reveal`:**

- `-2` *(default)*: Every compute party decrypts only its own ciphertexts and learns nothing about the others'. Must be called by every compute party, even if its tensor is empty.
- `-1`: Decrypts a broadcast tensor (identical at every compute party) for all compute parties.
- `>= 1`: Decrypts compute party `source_pid`'s ciphertexts for all compute parties.

See [`MPCMHE.decrypt`](mpc/mhe.md#encoding-and-encryption) for details.

### Switching to MPC

`.via_mpc` runs `fn` in the [MPC layer](../guides/switching.md) (E2S → `fn` → S2E). Call it at every party, including CP0 (since `fn` may need the dealer).

- **Per-party vs. broadcast:** By default, each compute party's tensor is switched in turn and returned to its owner. If the tensor is marked broadcast (identical at every compute party, such as an aggregate), the hub reports that in one small round and the tensor is switched once, yielding a broadcast result.
- **`mirrored=True`:** Switches as a broadcast tensor without the extra round.
- **`agree_with_cp0=False`:** Use when calling at compute parties only (`fn` requires no dealer), passing `mirrored` explicitly.
- **`exclude_parties`:** Skips the agreement round and switches each party's tensor independently.

## Indexing and iteration

| Operation | Description |
|---|---|
| `ct[i]` | Index or slice inside a `@sequre` function (see [Indexing](#indexing)) |
| `ct[i] = v` | Assign an element, slice, or block inside a `@sequre` function |
| `for row in ct` | Iterate over rows (requires `ndim > 1` and not transposed) |
| `bool(ct)` | `True` if the tensor contains data |

### Indexing

Indexing and assignment require a `@sequre` function:

- **Supported indices:** Integers (negative indices count from the end), step-1 slices, and `(row, column)` pairs of them. Diagonal-encoded tensors cannot be indexed (except a single row stored row-wise).
- **Views vs. masking:** Whole stored rows return views. Any slice that masks elements (anything other than whole stored rows, the entire vector, an empty range, or whole full ciphertexts) refreshes what it masks in one refresh council per call regardless of row count (no council for broadcast tensors). All parties holding parts of a tensor must take the same kind of range.
- **Broadcast slices:** Slicing a broadcast tensor keeps the result broadcast, so every party must take the same slice. Copy per-party slices (since whole rows are views) and clear their `_is_broadcast` flag.
- **Assignments (`ct[i] = v`):** Uses the same index rules and refresh council as `ct[i]`; `v` cannot be diagonal-encoded. Assigned whole rows reuse `v`'s ciphertexts directly, unless `v` is broadcast, in which case its ciphertexts are copied into a per-party target.

## Utility

| Method | Description |
|---|---|
| `.set(other)` | Replace all internal state from `other` |
| `.validate()` | Assert internal consistency |
| `.get_matmul_cost(other)` | Estimate matrix multiplication cost |
| `Ciphertensor.requires_collective(a, b)` | Check whether a collective op is needed due to transposition mismatch |
