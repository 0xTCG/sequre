# Ciphertensor Internals

`Ciphertensor[ctype]` is the typed container for CKKS ciphertexts (or plaintexts) in Sequre. It tracks shape, slot packing, and layout metadata so that higher-level types (`MPP`, `MPA`, `MPU`) can perform tensor algebra on encrypted data without manual bookkeeping.

## Data layout

```python
class Ciphertensor[ctype]:
    _data: list[ctype]              # Flat list of ciphertext/plaintext chunks
    shape: list[int]                # Logical tensor dimensions, e.g. [100, 50]
    slots: int                      # CKKS slots per chunk (= N/2 for ring degree N)
    _chunk_size: int                # Computed: prod(shape[:-1]) * ceil(shape[-1]/slots)
    _transposed: bool               # Logical transpose flag (no data movement)
    _diagonal_contiguous: bool      # Whether data is in diagonal packing order
    _skinny: bool                   # Whether the "short" dimension was moved first
    _is_broadcast: bool             # Whether all parties hold the same data
```

`_is_broadcast` marks tensors that are the same ciphertexts at every compute party: aggregates and trivially
encrypted public data. Refreshing such a tensor bootstraps each ciphertext once, collectively, and keeps the copies
identical.

### Chunk mapping

A matrix of shape `[m, n]` with `S` slots per ciphertext is stored as:

```
Row-wise: m rows × ceil(n/S) ciphertexts = m * ceil(n/S) total chunks
```

The `cipher_shape` property computes `[m, ceil(n/S)]`, reflecting the ciphertext-level grid.

### Transposition

`ct.T` returns a new `Ciphertensor` with `_transposed` flipped. **No data is moved** — the flag tells downstream operations to swap dimension interpretation. This matches NumPy's lazy-transpose semantics.

## Encoding modes

The `enc` static method selects between three strategies:

| Mode | Constant | When selected | Packing |
|---|---|---|---|
| Row-wise | `ENC_ROW` | `rows <= cols` (default) or 1-D | One row per ciphertext (or multi-cipher for wide rows) |
| Column-wise | `ENC_COL` | `rows > cols` | One column per ciphertext |
| Diagonal | `ENC_DIAG` | On request (`encoding=ENC_DIAG`, `enc_diag_wise`), or by a matrix product | Diagonal `d_k` of the matrix per ciphertext |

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

For a matrix $A \in \mathbb{R}^{m \times n}$, ciphertext $k$ ($k < \min(m, n)$) holds the cyclic diagonal

$$d_k[t] = A[(t + k) \bmod m,\; t \bmod n], \quad t = 0, \ldots, \max(m, n) - 1,$$

so the storage has shape $[\min(m, n), \max(m, n)]$, with `_skinny` set when $n < m$. A wide matrix ($m \le n$) is stored whole; a tall one only when $n$ divides $m$ (otherwise some elements are stored twice and others not at all), and `enc_diag_wise` refuses other tall matrices.

This layout enables vector-matrix multiplication via rotate-and-sum (for a row vector $v$ of length $m \le n$, replicated with period $m$):

$$(v^\top A)[t] = \sum_{k=0}^{\min(m, n)-1} \text{rot}(v, k)[t] \cdot d_k[t]$$

which costs $\min(m, n) - 1$ rotations and $\min(m, n)$ plaintext (or ciphertext) multiplies, compared to $m \times n$ multiplies in naive row packing. The M3 matmul kernels apply it to every row of the left operand.

## Key operations

### Indexing

`__getitem__` and `__setitem__` raise `NotImplementedError` at the library level — they require the **IR pass** to rewrite into actual ciphertext-level operations (masking, rotation, selection). This is by design: the compiler knows the access pattern at compile time and can emit optimal code.

### Arithmetic stubs

All arithmetic operators (`__add__`, `__mul__`, `__matmul__`, etc.) also raise `NotImplementedError`. The IR expressiveness pass rewrites these into calls to `mpc.mhe.iadd`, `mpc.mhe.imul`, etc. This separation keeps the library type-checkable while letting the compiler insert refresh/bootstrap/protocol-switch logic.

### Serialization

`Ciphertensor` supports Codon's `pickle`/`unpickle` protocol for network communication:

```
pickle order: _skinny → _diagonal_contiguous → _transposed → slots → shape → _data
```

This is used by `MPCComms` when sending encrypted tensors between parties.

### Helper methods

| Method | Description |
|---|---|
| `copy(shallow=False)` | Deep or shallow copy |
| `actual_shape` | Shape after applying transpose and skinny flags |
| `cipher_shape` | Shape in ciphertext units |
| `size` / `ndim` | Total elements / number of dimensions |
| `T` | Lazy transpose |
| `I(mpc)` | Encrypted identity matrix |
| `diagonal(idx)` | Extract a diagonal (requires `_diagonal_contiguous`) |
| `mask(mpc, i)` | One-hot mask on a 1-D ciphertensor |
| `getitemdup(mpc, i, new_size)` | Extract element `i` and duplicate across `new_size` slots |
| `aggregate(mpc)` | Collect and sum across all parties |

## Matrix products

`a @ b` picks a kernel from the operands' layouts and shapes. The [Ciphertensor reference](../api/ciphertensor.md#matrix-products)
has the table of kernels and their shape constraints. This section explains how the choice is made when the right
operand is a plaintext matrix.

### The cost selector

The key functions are `_switch_matmul_by_cost` and `_ndarray_matmul_route` in [stdlib/sequre/types/ciphertensor.codon](https://github.com/0xTCG/sequre/blob/develop/stdlib/sequre/types/ciphertensor.codon). When a row-wise `Ciphertensor` is multiplied by a plaintext `ndarray`, the router estimates the cost of five strategies from the operands' shapes:

```python
costs = (Ciphertensor._get_matmul_via_mpc_cost_by_shape(self.shape, other_shape, self.slots) if allow_mpc_switch else inf,  # decrypt, MPC matmul, re-encrypt
         Ciphertensor._get_matmul_v1_cost_by_shape(self.shape, other_shape, self.slots),    # M1: column-packed HE
         Ciphertensor._get_matmul_v2_cost_by_shape(self.shape, other_shape, self.slots),    # M2: row-packed HE
         Ciphertensor._get_matmul_v3_cost_by_shape(self.shape, other_shape, self.slots),    # M3: diagonal-packed HE
         Ciphertensor._get_matmul_bsgs_cost_by_shape(self.shape, other_shape, self.slots))  # BSGS: baby-step giant-step diagonals
return [MATMUL_VIA_MPC, MATMUL_V1, MATMUL_V2, MATMUL_V3, MATMUL_BSGS][argmin(costs)]
```

A strategy whose shape constraints do not hold costs `inf`, and the via-MPC path costs `inf` unless `mpc.allow_mpc_switch()` is active. `_switch_matmul_by_cost` then runs the route it returned. Column-wise and diagonal-encoded ciphertensors have routes of their own.

So the same `@` in the algorithm code can end up as a completely different computation path depending on tensor shapes and whether `mpc.allow_mpc_switch()` is active. Every party computes the same route, the trusted dealer included, because the costs depend on public data only. `DEBUG` mode can be enabled to see the cost breakdown printed at runtime.

The pure-HE strategies differ in how they pack matrix elements into CKKS ciphertext slots: column-wise (M1), row-wise (M2), or diagonal-wise (M3 and BSGS). Each has different rotation and multiplication costs depending on the matrix dimensions. The "Via MPC" path does the full E2S → Beaver matmul → S2E round-trip.

### The strategies

| Strategy | Label | Description |
|---|---|---|
| Via MPC | `Via MPC` | E2S → Beaver matmul → S2E |
| M1 | `M1` | Column-packed HE matmul |
| M2 | `M2` | Row-packed HE matmul |
| M3 | `M3` | Diagonal-packed HE matmul |
| BSGS | `BSGS` | Baby-step giant-step diagonal matmul (square plaintext of at most half the slots) |

The cheapest strategy wins, among those whose shape constraints hold (see the matrix products section of the [Ciphertensor API](../api/ciphertensor.md#matrix-products)). When `AllowMPCSwitch` is not active, the "Via MPC" cost is set to infinity and only pure-HE paths are considered. Column-wise (lazily transposed) and diagonal-encoded ciphertensors have no via-MPC path, nor does `Ciphertensor @ Ciphertensor`.

### Diagonal results

`mpc.default_allow_diagonal_results` says whether a matrix product may take a kernel whose result is diagonal-encoded (TNT, for a column-wise first factor); `True` by default. MPP and MPU operations clear it around their per-partition products by a plaintext operand, which they cut back to each party's rows (a diagonal storage cannot be cut by rows): such a product then takes M2 on the transposes. A product of two ciphertext operands sets it, whatever it was, and takes TNT where its first factor is column-wise and its second is not stored transposed; TNT's diagonal-encoded result is converted once through MPC, to row-wise partitions or, where each party's product has fewer columns than rows, column-wise ones, and cut to each party's rows on the shares where a party holds rows but fewer than the most.

## Cost model

The selector compares estimates built from these constants in `stdlib/sequre/constants.codon`, in seconds per
ciphertext operation:

| Constant | Value | Operation |
|---|---|---|
| `HE_ADD_COST_ESTIMATE` | 0.00002 | Addition |
| `HE_MUL_COST_ESTIMATE` | 0.0005 | Multiplication by a plaintext |
| `HE_MUL_RELIN_COST_ESTIMATE` | 0.011 | Ciphertext multiplication with relinearization |
| `HE_ROT_COST_ESTIMATE` | 0.010 | Rotation |
| `HE_ENC_COST_ESTIMATE` | 0.0094 | Encoding and encryption |
| `HE_DEC_COST_ESTIMATE` | 0.0392 | Decryption and decoding |
| `MHE_MPC_SWITCH_COST_ESTIMATE` | 0.0486 | One switch: the two above together |
| `MPC_BIG_INT_MUL_COST` | 0.0000298 | One multiplication of share-sized integers |

The lesson of the table holds beyond the selector: an operation with a plaintext is some twenty times cheaper than
one between two ciphertexts, and rotations cost as much as ciphertext multiplications.

## Next steps

- **[Shechi runtime](shechi-runtime.md)** — The collective protocols that Ciphertensor relies on.
- **[Ciphertensor API](../api/ciphertensor.md)** — Public interface reference.
- **[CKKS operations](ckks-operations.md)** — What happens inside each evaluator call.
