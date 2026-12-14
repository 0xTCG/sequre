# MPA — Multiparty Aggregate

_Defined in `stdlib/sequre/types/multiparty_aggregate.codon`_

`MPA[S, dtype]` represents a tensor where each compute party holds an **additive share** of the global value, either in plaintext, encrypted, or summed into a collective encrypted aggregate.

## Construction

```python
from sequre.types.multiparty_aggregate import MPA

# From plaintext shares (each party passes its own share; CP0's is ignored)
mpa = MPA(mpc, my_plaintext_share)

# From an encrypted Ciphertensor share
mpa = MPA(mpc, my_ciphertensor)
```

The logical value of the `MPA` is the sum of the compute parties' shares.

## Factory methods

| Method | Description |
|---|---|
| `MPA.enc(mpc, data)` | Create a plaintext `MPA` whose value is `data` (CP1 holds `data`, others hold zeros; call `.encrypt()` to encrypt) |
| `MPA.rand(shape, distribution, mpc, plain=False)` | Create a random `MPA` (plaintext or encrypted) |

## Properties and state queries

| Property / Method | Type | Description |
|---|---|---|
| `.shape` | `S` | Current tensor shape |
| `.partition_shape` | `list[int]` | Raw local share shape |
| `.ndim` | `int` | Number of dimensions |
| `.T` | `MPA` | Transpose |
| `.I` | `MPA` | Identity matrix |
| `.modulus` | `mpc_uint` | MPC modulus |
| `.has_plain()` | `bool` | Whether a plaintext share is present |
| `.has_encryption()` | `bool` | Whether an encrypted share is present |
| `.has_distributed()` | `bool` | Whether a plaintext or encrypted share is present |
| `.has_aggregate()` | `bool` | Whether the summed encrypted aggregate is present |
| `.is_plain()` | `bool` | Plaintext share only |
| `.is_distributed()` | `bool` | Plaintext/encrypted share without an aggregate |
| `.is_aggregate()` | `bool` | Aggregate only |
| `.is_empty()` | `bool` | No components present |

## Operators

| Operator | Description |
|---|---|
| `a + b`, `a - b` | Addition / subtraction with automatic component selection |
| `a * b` | Element-wise multiplication with lazy aggregation |
| `a @ b` | Matrix multiplication |
| `a / b` | Division by a scalar |
| `a ** n` | Integer exponentiation of the summed value (see [Powers](#powers)) |
| `-a` | Negation |
| `a > b`, `a < b` | Comparison against a scalar via [MPC switching](../guides/switching.md) |
| `a[i]`, `a[i] = v` | Indexing and slicing (see [Indexing and assignment](#indexing-and-assignment)) |
| `bool(a)` | Non-empty check |
| `len(a)` | Length of first dimension |

### Powers

`a ** n` raises the logical value (the sum of shares) to the integer power `n` via `n - 1` multiplications:

- **Aggregate-only `MPA`:** Computes the power on the aggregate directly across all parties.
- **`MPA` holding shares:** Multiplies each compute party's encrypted share by the aggregate raised to `n - 1`, returning encrypted shares. Like `a * a`, `a` retains any encryption and aggregate it built.
- **Special cases:** `a ** 0` returns ones (as `.ones()`), `a ** 1` returns a copy, and a negative `n` raises `ValueError` at every party.

### Indexing and assignment

Call `a[i]` and `a[i] = v` at every party with the same index. Negative indices count from the end; out-of-range indices raise `IndexError`. Compute parties are expected to hold their `MPA`s in the same state (all in the clear or all encrypted).

**Assigning an `MPA` `v` (including `a[i] += w`):**

1. **Representation choice:** The write updates whichever single representation covers both sides, in priority order:
    - Plaintext shares if both hold them.
    - The aggregate if both hold it.
    - Encrypted shares if each side holds encrypted or plaintext shares (plaintext shares are encrypted in the other side's ciphertext layout, or vector layout for vectors).
    - Otherwise (one side is aggregate-only), the other side is aggregated in one round among compute parties and the aggregate is updated (`a[i] + v` may instead add the aggregate into the hub's encrypted share).
2. **State updates:** `a` keeps only the updated representation; assigning an encrypted value makes `a` encrypted for future operations. `v` is unchanged (aside from caching any encryption or aggregate built while evaluating `a[i] + v`) and does not alias `a`.
3. **Shape checks:** `v`'s shape must match the target selection, or match it with leading size-1 axes omitted (e.g., `m[1:2] = vec`; plaintext shares broadcast like NumPy). Mismatched shapes raise `ValueError` at every compute party before any HE work, leaving `a` untouched (more dimensions than the selection fails to compile).
4. **Unsupported layouts:** Diagonal storage, assigning a row-wise row into column-wise shares (or vice versa), and writing 2+ elements of a column-wise row into an incompatible vector raise `NotImplementedError` at every compute party before HE work.

**Assigning a `float` `v`:**

- Sets the hub's share to `v` and the other compute parties' shares to `0` (either in plaintext or as trivial ciphertexts in the share's layout), or sets `v` across every party's copy of an aggregate.
- Any backup encryption or aggregate held alongside plaintext shares is cleared (call `encrypt()` or `aggregate()` to rebuild).
- Values written into `a` (whether `MPA` or `float`) are copied first, so writing into a view never mutates its parent or an earlier operand like `m` in `m + c`.

## Reveal and encryption

| Method | Description |
|---|---|
| `.encrypt()` | Encrypt plaintext share to `Ciphertensor` |
| `.aggregate()` | Sum plaintext or encrypted shares into the collective aggregate |
| `.reveal()` | Reveal the sum of shares to all compute parties |
| `.reveal_local()` | Reveal only this party's share (call at every compute party) |
| `.level()` | Minimum encryption level |

- **`.reveal()`:** Discloses the sum of the shares to every compute party and nothing else. Plaintext shares are exchanged under pairwise masks that cancel in the sum (fixed-point with twice the MPC fraction bits for floats, 64 by default, and exact for integers); encrypted shares are summed via the aggregate.
- **`.reveal_local()`:** Returns this compute party's own share (either its plaintext share directly or its encrypted share decrypted to it alone). If an `MPA` holds *only* its aggregate (identical ciphertexts at every party), it has no per-party share and `reveal_local()` reveals the global sum to every compute party.

## Distributed operations

| Method | Description |
|---|---|
| `.sum(axis)` | Sum along `axis` of each share as held (plaintext, encrypted, or aggregate) |
| `.dot(axis)` | Compute `(x * x).sum(axis)` |

## Shape manipulation

| Method | Description |
|---|---|
| `.expand_dims(axis=0)` | Insert a dimension of size `1` (1-D only) |
| `.pad_with_value(val, size, axis, ...)` | Append `size` columns (`axis=1`) summing to `val` |
| `.erase_element(index)` | Remove element at `index` |
| `.filter(mask)` | Boolean mask filtering |
| `.hstack(other)` | Horizontal concatenation |

*(For `.pad_with_value`, the hub's share and encryption hold `val` while other compute parties hold `0`; an aggregate takes `val` directly and stays an aggregate.)*

## Protocol switching

| Method | Description |
|---|---|
| `.via_mpc(fn, *args)` | Convert to `Sharetensor`, run `fn`, and convert back |
| `.sign(*args)` | Secure sign function |

!!! info "Automatic MPC switching"
    Comparisons (`>`, `<`) switch via MPC automatically. See [MPC and MHE switching](../guides/switching.md).

## Conversion and creation

| Method | Description |
|---|---|
| `.astype(T)` | Cast to another `dtype` |
| `.to_fp()` | Convert to fixed-point representation |
| `.copy()` | Deep copy all components |
| `.zeros(shape)` / `.zeros()` | Zero tensor |
| `.ones(...)` | Plaintext `MPA` of ones (hub holds ones, other compute parties hold zeros) |
| `.rand(distribution, ...)` | Random tensor |
| `.get_matmul_cost(other)` | Estimate matrix multiplication cost |
