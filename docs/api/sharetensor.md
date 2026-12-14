# Sharetensor

_Defined in `stdlib/sequre/types/sharetensor.codon`_

`Sharetensor[TP]` is Sequre's additive secret-sharing tensor. It stores a scalar, vector, or matrix split into one additive share per compute party.

## Type parameter

| Parameter | Description |
|---|---|
| `TP` | Underlying unsigned integer type (`mpc_uint`, `UInt[192]` by default) |

## Fields

| Field | Type | Description |
|---|---|---|
| `share` | `TP` | This party's additive share of the secret value |
| `x_r` | `TP` | Beaver-triple reconstruction mask component |
| `r` | `TP` | Random mask component |
| `modulus` | `mpc_uint` | Modulus for arithmetic (ring or prime field) |
| `sqrt` | `TP` | Cached square root, when computed |
| `sqrt_inv` | `TP` | Cached inverse square root, when computed |
| `fp` | `bool` | Whether the tensor uses fixed-point encoding |
| `public` | `bool` | Whether the value is public (known to all parties) |
| `diagonal` | `bool` | Whether the tensor is a diagonal matrix |

## Construction

### `Sharetensor.enc(mpc, value, ...)`

Secret-shares a plaintext value across the compute parties.

- **Without `source_pid`:** Shares the trusted dealer's copy of `value`.
- **With `source_pid` and `modulus`:** Shares party `source_pid`'s `value`; the arguments passed by the other parties only supply the shape.

```python
from sequre import Sharetensor as Stensor

a = Stensor.enc(mpc, 42)        # Share an integer from the dealer
v = Stensor.enc(mpc, [1, 2, 3]) # Share a vector from the dealer
```

### Factory methods

| Method | Description |
|---|---|
| `Sharetensor.enc(mpc, data)` | Secret-share the dealer's `data` |
| `Sharetensor.enc(mpc, data, source_pid, modulus)` | Secret-share party `source_pid`'s `data` under `modulus` |
| `Sharetensor.zeros(size, modulus)` | Zero-filled vector |
| `Sharetensor.zeros(rows, cols, modulus)` | Zero-filled matrix |
| `Sharetensor.zeros(shape, modulus)` | Zero-filled tensor from a shape tuple |
| `Sharetensor.ones(shape, mpc, modulus)` | Ones-filled fixed-point matrix |
| `Sharetensor.rand(shape, distribution, mpc)` | Random fixed-point matrix using the default modulus |
| `Sharetensor.rand(shape, distribution, mpc, modulus)` | Random fixed-point matrix using an explicit modulus |
| `Sharetensor.range(start, stop, modulus)` | Public range vector |
| `Sharetensor.collective_load(mpc, path, rows, cols, binary)` | Load a partitioned matrix from files across parties |

## Properties and state queries

| Property / Method | Type | Description |
|---|---|---|
| `.ndim` | `int` | Number of dimensions (`0` for scalars) |
| `.size` | `int` | Total element count |
| `.shape` | `list[int]` | Tensor shape |
| `.cohort_shape` | `list[int]` | Alias for `.shape` |
| `.partition_shape` | `list[int]` | Alias for `.shape` |
| `.T` | `Sharetensor` | Transpose |
| `.I` | `Sharetensor` | Identity matrix |
| `.is_fp()` | `bool` | Whether fixed-point encoding is active |
| `.is_public()` | `bool` | Whether the value is known to all parties |
| `.is_empty()` | `bool` | Whether the tensor contains no elements |
| `.is_partitioned()` | `bool` | Whether Beaver partitions are cached |

## Revealing

### `.reveal(mpc) -> plaintext`

Reconstructs the secret by combining shares from all compute parties and returns the plaintext value.

```python
result = (a + b).reveal(mpc)
print(result)  # 55
```

### `.publish(mpc) -> Sharetensor`

Reveals the tensor in place, stores the plaintext result, sets `public = True`, and returns `self`.

## Arithmetic

All standard operators are supported and rewritten by the `@sequre` compiler pass:

| Operation | Syntax | Protocol |
|---|---|---|
| Addition | `a + b` | Local addition (no communication) |
| Subtraction | `a - b` | Local subtraction |
| Multiplication | `a * b` | Beaver-triple protocol |
| Matrix multiply | `a @ b` | Beaver-triple protocol (or local multiply for a public `ndarray`) |
| Division | `a / b` | Fixed-point iterative protocol |
| Power | `a ** n` | Repeated multiplication |
| Comparison | `a > b`, `a < b`, `a == b`, `a != b` | Sign or equality test (see [Comparisons](#comparisons)) |
| Dot product | `a.dot(mpc, b, axis=0)` | Beaver inner product |

In-place variants (`+=`, `-=`, `*=`, `**=`) are also supported.

**Notes on arithmetic behaviour:**

- **Public `ndarray` matmul:** When multiplying by a public `ndarray`, each party multiplies its own shares locally modulo the modulus. A float `ndarray` multiplied by fixed-point shares adds one truncation.
- **Cached Beaver partitions:** Adding two secret tensors preserves cached Beaver partitions only when both operands have them (yielding their sum); otherwise the result has none and is partitioned on the next product. A public sum keeps the secret operand's partitions, shifted by the public value.
- **Operand immutability:** Arithmetic never mutates an operand's shares or creates shared lists across operands at any party (`A + A.I` leaves `A` unchanged). Products may cache Beaver partitions in an operand, and `sqrt` may cache its roots.
- **Modulus matching:** Every two-`Sharetensor` operation (`+`, `-`, `*`, `/`, `@`, `dot`, `append`, `extend`, `hstack`, `vstack`, item assignment, and the division helpers `fp_div` and `decor_div`) checks that both operands use the same modulus before any communication round, raising `ValueError` if they differ.

### Comparisons

`a > b`, `a < b`, `a == b`, and `a != b` return `0`/`1` integer shares.

- Either operand may be a public `int`, `float`, `mpc_uint` constant, or public `Sharetensor` (counted once).
- If either side is fixed-point, both are promoted to fixed-point.
- Comparisons evaluate the difference $d = a - b$ (scaled by $2^F$ in raw fixed-point units) and test its sign or whether it is zero.

| Modulus | `>`, `<` | `==`, `!=` |
|---|---|---|
| **Ring ($2^L$)** | Exact sign test | Exact equality test (`mpc.boolean.is_nonzero`, 3 rounds) |
| **Field ($p = 2^L - c$)** | Exact on integers/wide differences; statistical on fixed-point differences | Exact equality test (`mpc.boolean.is_nonzero`, 4 rounds) |

**Bit widths and guarantees by modulus:**

- **Ring ($2^L$):** Both sign and equality tests are exact. They inspect $K + 1$ bits (`>`, `<`) or $K$ bits (`==`, `!=`) for fixed-point differences ($\lvert d \rvert < 2^K$), $K + F + 1$ bits inside `mpc.delayed_truncation()`, and all $L$ bits for integers or wide differences (such as an integer put in fixed-point or a constant beyond the fixed-point range).
- **Field ($p = 2^L - c$):**
    - `==` and `!=` are exact for every difference (`is_nonzero`, about a quarter of a sign test's cost).
    - `>` and `<` are exact (`mpc.boolean.is_positive` over all $L$ bits) for integers, wide differences, and inside `mpc.delayed_truncation()`.
    - For a difference of two fixed-point values on the field, `>` and `<` check $K + F$ bits and have an error probability of about $2\lvert d \rvert / 2^{K+F}$. Within the fixed-point range this stays below $2^{1-F}$ ($2^{-31}$ with 192-bit shares, $2^{-63}$ with 256-bit shares), and is about $2^{-63}$ for values near $1$ with 192-bit shares.

## Fixed-point support

Sequre encodes real numbers in fixed point inside the integer secret-sharing ring. Whenever both operands of `*`, `@`, `dot`, or `/` are in fixed-point mode (`fp = True`), the runtime truncates the result back to `f` fractional bits automatically.

```python
a_fp = a.to_fp()             # Convert to fixed-point representation
result = a_fp * b_fp         # Truncation happens automatically inside mul
plain = result.reveal(mpc)   # Reveals as floating-point
```

Manual truncation via `.trunc(mpc.fp)` or `.itrunc(mpc)` is available for custom protocols (such as deferred truncation or polynomial evaluation), but is not needed for standard arithmetic.

## Shape and data manipulation

| Method | Description |
|---|---|
| `.expand_dims(axis=0)` | Insert a new axis |
| `.expand_values(n)` | Broadcast to `n` copies |
| `.reshape(shape)` | Reshape the tensor |
| `.flatten()` | Flatten to 1-D |
| `.reverse()` | Reverse along the first axis (in place) |
| `.filter(mask)` | Boolean mask filtering |
| `.erase_element(index)` | Remove element at `index` from a vector |
| `.append(other)` | Append another `Sharetensor` as a single element |
| `.extend(other)` | Concatenate elements of another `Sharetensor` |
| `.hstack(other)` | Horizontal stack (side by side) |
| `.vstack(other)` | Vertical stack (top to bottom) |
| `.pad(rows, cols)` | Pad matrix with zeros |
| `.pad_right(size)` | Extend vector with zeros on the right |
| `.pad_left(size)` | Prepend zeros to vector |
| `.pad_with_value(val, size, axis, mpc)` | Pad along `axis` with `val` |
| `.sum(axis=0, keepdims=False)` | Sum along `axis` |
| `.T` | Transpose |

## Conversion

| Method | Description |
|---|---|
| `.to_fp()` | Convert to fixed-point representation |
| `.to_bits(mpc, bitlen, delimiter_prime)` | Bit decomposition |
| `.diag(other)` | Create diagonal matrix with values from `other` |
| `.diagonal_contig(antidiagonal=False)` | Extract diagonal elements into a contiguous vector |
| `.diagonal_transpose(skinny)` | Specialized diagonal matrix transpose |
| `.copy()` | Deep copy |

## Partition management (Beaver triples)

| Method | Description |
|---|---|
| `.set_partitions(partitions)` | Store Beaver partitions `(x_r, r)` |
| `.get_partitions()` | Return existing `(x_r, r)` tuple |
| `.get_partitions(mpc, force=False)` | Compute and return Beaver partitions |
| `.validate_partitions(mpc, message="")` | Assert partitions reconstruct to the share |
| `.beaver_reveal(mpc)` | Reveal Beaver partitions as fixed-point floats |

## Truncation

| Method | Description |
|---|---|
| `.trunc(fp, k, m)` | Fixed-point truncation with precision parameters |
| `.itrunc(mpc, k, m)` | In-place truncation |

## I/O

| Method | Description |
|---|---|
| `Sharetensor.read_beaver_vector(mpc, f, f_mask, length, modulus, binary)` | Read Beaver-masked vector shares from files |
| `Sharetensor.read_beaver_matrix(mpc, f, f_mask, rows, cols, modulus, binary)` | Read Beaver-masked matrix shares from files |
| `Sharetensor.read_filtered_matrix(mpc, f, f_mask, imask, jmask, ...)` | Read filtered matrix rows/columns by index masks |

## Indexing and iteration

| Operation | Description |
|---|---|
| `len(s)` | Length of first dimension |
| `bool(s)` | Nonzero check |
| `int(s)` | Cast share to `int` |
| `s[i]` | Slice at index |
| `s[i] = v` | Set slice at index |
| `for row in s` | Iterate along first axis |
