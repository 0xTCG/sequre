# MPA — Multiparty Aggregate

_Defined in `stdlib/sequre/types/multiparty_aggregate.codon`_

`MPA[S, dtype]` represents data where each party holds an **additive share** of the global value, optionally encrypted.

---

## Construction

```python
from sequre.types.multiparty_aggregate import MPA

# From plaintext: every party's argument is its own share, and the MPA's value is their sum (CP0's is ignored)
mpa = MPA(mpc, my_plaintext_share)

# From encrypted data
mpa = MPA(mpc, my_ciphertensor)
```

Every compute party holds an MPA the same way: construct it from the same kind of value at every compute party, and call `.encrypt()` at every compute party or at none.

## Factory methods

| Method | Description |
|---|---|
| `MPA.enc(mpc, data)` | MPA whose value is `data`: CP1's share is `data`, the others' zeros, all in the clear (`.encrypt()` encrypts them) |
| `MPA.rand(shape, distribution, mpc, plain=False)` | Random MPA, plaintext or encrypted |

## Properties and state queries

| Property / Method | Type | Description |
|---|---|---|
| `.shape` | `S` | Current tensor shape |
| `.partition_shape` | `list[int]` | Raw partition shape |
| `.ndim` | `int` | Number of dimensions |
| `.T` | `MPA` | Transpose |
| `.I` | `MPA` | Identity matrix |
| `.modulus` | `mpc_uint` | MPC modulus |
| `.has_plain()` | `bool` | Plaintext component present? |
| `.has_encryption()` | `bool` | Encrypted component present? |
| `.has_distributed()` | `bool` | Plaintext or encrypted present? |
| `.has_aggregate()` | `bool` | Aggregated component present? |
| `.is_plain()` | `bool` | Only plaintext? |
| `.is_distributed()` | `bool` | Plaintext/encrypted without aggregate? |
| `.is_aggregate()` | `bool` | Only aggregated? |
| `.is_empty()` | `bool` | No components? |

## Operators

| Operator | Description |
|---|---|
| `a + b` | Addition with smart component selection |
| `a - b` | Subtraction |
| `a * b` | Multiplication with lazy aggregation |
| `a @ b` | Matrix multiplication |
| `a / b` | Division by scalar |
| `a ** n` | The value (the sum of the shares) to the power `n`. See [Powers](#powers) |
| `-a` | Negation |
| `a > b` | Secure greater-than (uses [MPC switching](../guides/switching.md) internally) |
| `a < b` | Secure less-than (uses [MPC switching](../guides/switching.md) internally) |
| `a[i]`, `a[i] = v` | Indexing and slicing, at every party with the same index. See [Indexing and assignment](#indexing-and-assignment) |
| `bool(a)` | Boolean conversion |
| `len(a)` | Length of first dimension |

### Powers

- The value (the sum of the shares) to the power `n`, as `n - 1` products `a * a` give it: an MPA that is only an aggregate gives the aggregate's power (every party alike); one that holds shares gives each compute party's encrypted share times the aggregate's power `n - 1` (encrypted shares; `a` keeps the encryption and aggregate it built, as `a * a` does).
- `a ** 0` is ones (as `.ones()`), `a ** 1` a copy, a negative `n` raises `ValueError` at every party

### Indexing and assignment

- Indexing and slicing, at every party with the same index; negative ints count from the end (an int out of range raises `IndexError`).
- An MPA `v` (also `a[i] += w`, which sets `a[i] + w`) is written into one representation of the value: shares in the clear if both hold them; else the aggregate if both hold it; else encrypted shares, if each side holds them or a share in the clear to encrypt; else (one side holds only the aggregate) the aggregate, after aggregating the other side (one round among the compute parties; `a[i] + v` may instead add the aggregate into the hub's encrypted share).
- A share in the clear is encrypted in the layout of the other side's ciphertexts, a vector's as a vector.
- `a` then holds that representation only: after an element set from an encrypted value, `a` holds its share encrypted, and later operations on it run on ciphertexts.
- `v` is left as it was (it may keep the encryption or aggregate it built, as in `a[i] + v`), and a later write into `a` does not reach it.
- The value's shape must be the selection's, or the selection's without its leading ones (`m[1:2] = <a vector>`; shares in the clear broadcast as NumPy does); another shape raises `ValueError` (a value of more dimensions than the selection does not compile), and a layout that ciphertext setitems do not implement (two or more rows encrypted row-wise into column-wise shares, or the reverse) `NotImplementedError`, at every compute party before any HE work, leaving `a` as it was.
- A float `v` sets the selected entries of the value: the hub's share takes `v` and the other compute parties' shares 0, in the clear or encrypted (trivial ciphertexts of the public value, in the share's layout), and an aggregate takes `v` in every copy alike; an encryption or aggregate kept beside shares in the clear is dropped (`encrypt()`, `aggregate()` rebuild it).
- What a setitem writes, of an MPA or a float, is copied first, so an MPA sharing storage with this one (a view's parent, the operand of `m + c`) is left as it was: a setitem on a view does not write through.
- The compute parties are expected to hold the MPAs alike (all in the clear or all encrypted)

## Reveal and encryption

| Method | Description |
|---|---|
| `.encrypt()` | Convert plaintext to encrypted component |
| `.aggregate()` | Aggregate plaintext/encrypted into aggregated component |
| `.reveal()` | The sum of the shares, to every compute party, and nothing else about them. Shares every compute party holds in the clear are sent under pairwise masks that cancel in the sum (fixed point with twice the MPC fraction bits for floats, 64 by default; ints exact); encrypted ones go through the aggregate |
| `.reveal_local()` | This compute party's own share: in the clear a copy, or an encrypted share decrypted to it alone (call it at every compute party). An MPA that holds only its aggregate, the same ciphertexts at every party, has no share of its own: revealing it reveals the sum, to every compute party |
| `.level()` | Minimum encryption level |

## Distributed operations

| Method | Description |
|---|---|
| `.sum(axis)` | Sum along axis of each share as held (in the clear, encrypted, or the aggregate) |
| `.dot(axis)` | `(x * x).sum(axis)` |

## Shape manipulation

| Method | Description |
|---|---|
| `.expand_dims(axis=0)` | Insert dimension (1-D only) |
| `.pad_with_value(val, size, axis, ...)` | Append `size` columns (axis 1) whose entries add up to `val`: the hub's share and its encryption hold `val` and the other parties' 0; an aggregate takes `val` and stays one |
| `.erase_element(index)` | Remove element by index |
| `.filter(mask)` | Boolean mask filtering |
| `.hstack(other)` | Horizontal concatenation |

## Protocol switching

| Method | Description |
|---|---|
| `.via_mpc(fn, *args)` | Execute function through the [MPC layer](../guides/switching.md) (converts to Sharetensor, runs fn, converts back) |
| `.sign(*args)` | Secure sign function |

!!! info
    Comparisons (`>`, `<`) automatically use `via_mpc` under the hood. See the [MPC and MHE switching](../guides/switching.md) page.

## Conversion and creation

| Method | Description |
|---|---|
| `.astype(T)` | Cast to different dtype |
| `.to_fp()` | Convert to floating point |
| `.copy()` | Deep copy all components |
| `.zeros(shape)` / `.zeros()` | Zero tensor |
| `.ones(...)` | An MPA whose value is ones, in the clear: the hub's share ones, the other compute parties' zeros |
| `.rand(distribution, ...)` | Random values |
| `.get_matmul_cost(other)` | Estimate matmul cost |
