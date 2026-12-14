# Ciphertensor Internals

`Ciphertensor[ctype]` wraps CKKS ciphertexts (or plaintexts) with shape, slot-packing, and layout metadata so higher-level types (`MPP`, `MPA`, `MPU`) can express tensor algebra without manual ciphertext bookkeeping.

## Data layout

```python
class Ciphertensor[ctype]:
    _data: list[ctype]              # Flat list of ciphertext/plaintext chunks
    shape: list[int]                # Logical tensor dimensions, e.g. [100, 50]
    slots: int                      # CKKS slots per chunk (= N/2 for ring degree N)
    _chunk_size: int                # prod(shape[:-1]) * ceil(shape[-1] / slots)
    _transposed: bool               # Lazy transpose flag (no data movement)
    _diagonal_contiguous: bool      # Diagonal packing flag
    _skinny: bool                   # Whether the short dimension is stored first
    _is_broadcast: bool             # Whether all compute parties hold identical ciphertexts
```

When `_is_broadcast` is `True` (as on `MPA` aggregates and trivially encrypted public data), collective refreshes bootstrap each ciphertext once across all parties, keeping every party's copy identical.

### Chunk mapping

A row-wise `[m, n]` matrix with `S` slots per ciphertext is stored as `m * ceil(n / S)` chunks (exposed by `cipher_shape` as `[m, ceil(n / S)]`).

### Transposition

`ct.T` flips `_transposed` without moving data, matching NumPy's lazy-transpose semantics.

## Encoding modes

`Ciphertensor.enc` selects a layout from the tensor's shape unless `encoding` is specified:

| Mode | Constant | Default selection | Packing |
|---|---|---|---|
| Row-wise | `ENC_ROW` | `rows <= cols` or 1-D | One row per ciphertext (or multiple chunks for wide rows) |
| Column-wise | `ENC_COL` | `rows > cols` | One column per ciphertext |
| Diagonal | `ENC_DIAG` | Explicit (`encoding=ENC_DIAG`, `enc_diag_wise`) or matmul output | Cyclic diagonals $d_k$ per ciphertext |

```python
@staticmethod
def enc(mpc, data, padding=0, encoding=""):
    if not encoding:
        encoding = mpc.default_ciphertensor_encoding
    if not encoding:
        encoding = ENC_ROW if data.shape[0] <= data.shape[-1] else ENC_COL
    ...
```

### Diagonal packing

For $A \in \mathbb{R}^{m \times n}$, ciphertext $k$ ($k < \min(m, n)$) stores cyclic diagonal $k$:

$$d_k[t] = A[(t + k) \bmod m,\; t \bmod n], \quad t = 0, \ldots, \max(m, n) - 1$$

Storage has shape $[\min(m, n), \max(m, n)]$, setting `_skinny` when $n < m$. Wide matrices ($m \le n$) pack cleanly; tall matrices ($m > n$) pack only when $n \mid m$ (otherwise elements repeat or drop, so `enc_diag_wise` rejects them).

For a row vector $v$ of length $m \le n$ replicated with period $m$, vector–matrix multiplication becomes rotate-and-sum:

$$(v^\top A)[t] = \sum_{k=0}^{\min(m, n)-1} \text{rot}(v, k)[t] \cdot d_k[t]$$

This requires $\min(m, n) - 1$ rotations and $\min(m, n)$ multiplies instead of $m \times n$ multiplies. The M3 kernel applies this across all rows of the left operand.

## Key operations

### Compiler-rewritten stubs

`__getitem__`, `__setitem__`, and all arithmetic operators (`__add__`, `__mul__`, `__matmul__`, etc.) raise `NotImplementedError` if invoked directly on a `Ciphertensor`. Inside `@sequre` functions, the compiler's expressiveness pass rewrites them into `mpc.mhe.*` and `Internal.secure_*` calls so the compiler can manage refreshes, layouts, and protocol switching.

### Serialization

Network sends via `MPCComms` use Codon's `pickle`/`unpickle` protocol in this field order:

```
_skinny → _diagonal_contiguous → _transposed → slots → shape → _data
```

### Helper methods

| Method | Description |
|---|---|
| `copy(shallow=False)` | Deep or shallow copy |
| `actual_shape` | Physical shape accounting for `_transposed` and `_skinny` |
| `cipher_shape` | Shape in ciphertext chunks |
| `size` / `ndim` | Total elements / number of dimensions |
| `T` | Lazy transpose |
| `I(mpc)` | Encrypted identity matrix |
| `diagonal(idx)` | Extract diagonal `idx` (requires `_diagonal_contiguous`) |
| `mask(mpc, i)` | One-hot mask on a 1-D `Ciphertensor` |
| `getitemdup(mpc, i, new_size)` | Extract element `i` and duplicate across `new_size` slots |
| `aggregate(mpc)` | Collect and sum across all compute parties |

## Matrix products

`a @ b` selects a kernel from operand shapes and layouts (see [Ciphertensor matrix products](../api/ciphertensor.md#matrix-products) for the full compatibility table).

### The cost selector

When multiplying a row-wise `Ciphertensor` by a plaintext `ndarray`, `_ndarray_matmul_route` and `_switch_matmul_by_cost` in [stdlib/sequre/types/ciphertensor.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/types/ciphertensor.codon) score five candidate strategies using public shapes:

```python
costs = (Ciphertensor._get_matmul_via_mpc_cost_by_shape(self.shape, other_shape, self.slots) if allow_mpc_switch else inf,
         Ciphertensor._get_matmul_v1_cost_by_shape(self.shape, other_shape, self.slots),    # M1: column-packed HE
         Ciphertensor._get_matmul_v2_cost_by_shape(self.shape, other_shape, self.slots),    # M2: row-packed HE
         Ciphertensor._get_matmul_v3_cost_by_shape(self.shape, other_shape, self.slots),    # M3: diagonal-packed HE
         Ciphertensor._get_matmul_bsgs_cost_by_shape(self.shape, other_shape, self.slots))  # BSGS: baby-step giant-step
return [MATMUL_VIA_MPC, MATMUL_V1, MATMUL_V2, MATMUL_V3, MATMUL_BSGS][argmin(costs)]
```

Strategies whose shape constraints fail (or `Via MPC` when `mpc.allow_mpc_switch()` is inactive) cost `inf`, and `_switch_matmul_by_cost` executes the minimum-cost route. Column-wise and diagonal-encoded tensors use separate routes with no via-MPC path (nor does `Ciphertensor @ Ciphertensor`).

Because all cost inputs are public, every party (including CP0) chooses the same route. Enable `DEBUG = True` in `settings.codon` to print cost breakdowns at runtime.

### The strategies

| Strategy | Description |
|---|---|
| `Via MPC` | E2S → Beaver matmul → S2E |
| `M1` | Column-packed HE matmul |
| `M2` | Row-packed HE matmul |
| `M3` | Diagonal-packed HE matmul |
| `BSGS` | Baby-step giant-step diagonal matmul (square plaintext matrix with $\le S/2$ rows) |

### Diagonal results

`mpc.default_allow_diagonal_results` (`True` by default) controls whether matrix products may return diagonal-encoded outputs (specifically TNT for a column-wise first factor):

- **Plaintext `MPP`/`MPU` products:** `MPP` and `MPU` clear `default_allow_diagonal_results` around per-partition products with a plaintext operand (because those products must be sliced back to each party's rows, which diagonal storage does not support), forcing `M2` on the transposes instead.
- **Encrypted × encrypted products:** Two-ciphertext products always enable TNT when the first factor is column-wise and the second is not stored transposed, then convert the diagonal result once through MPC into row-wise partitions (or column-wise when each party's output has fewer columns than rows), slicing uneven partitions on the shares.

## Cost model

The selector builds cost estimates from these timing constants in `stdlib/sequre/constants.codon` (seconds per ciphertext operation):

| Constant | Value (s) | Operation |
|---|---|---|
| `HE_ADD_COST_ESTIMATE` | `0.00002` | Ciphertext addition |
| `HE_MUL_COST_ESTIMATE` | `0.0005` | Multiplication by a plaintext |
| `HE_MUL_RELIN_COST_ESTIMATE` | `0.011` | Ciphertext × ciphertext with relinearization |
| `HE_ROT_COST_ESTIMATE` | `0.010` | Slot rotation |
| `HE_ENC_COST_ESTIMATE` | `0.0094` | Encoding and encryption |
| `HE_DEC_COST_ESTIMATE` | `0.0392` | Decryption and decoding |
| `MHE_MPC_SWITCH_COST_ESTIMATE` | `0.0486` | One switch (encode/encrypt + decrypt/decode) |
| `MPC_BIG_INT_MUL_COST` | `0.0000298` | Multiplication of share-width integers |

In general, plaintext multiplications are ~20× cheaper than ciphertext multiplications, and rotations cost roughly as much as ciphertext multiplications.

## Next steps

- **[Shechi runtime](shechi-runtime.md)** — The collective protocols backing `Ciphertensor`.
- **[Ciphertensor API](../api/ciphertensor.md)** — Public interface and kernel compatibility table.
- **[CKKS operations](ckks-operations.md)** — Low-level evaluator details.
