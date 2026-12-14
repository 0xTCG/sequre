# MPP — Multiparty Partition

_Defined in `stdlib/sequre/types/multiparty_partition.codon`_

`MPP[S, dtype]` represents a tensor that is **horizontally partitioned** across the compute parties. Each compute party holds a contiguous block of rows of the global matrix.

## Construction

```python
from sequre.types.multiparty_partition import MPP

# From local plaintext rows (each compute party supplies its own rows)
mpp = MPP(mpc, local_rows)

# From a Ciphertensor (each compute party supplies encrypted local data)
mpp = MPP(mpc, local_ciphertensor)
```

!!! note "Placeholder on CP0 and unequal partitions"
    Party 0 (the trusted dealer) holds a zero-filled placeholder; actual data lives on parties 1..N. Compute parties may hold different numbers of rows (or none at all, `ratio = 0`). Call every operation at **every** party (including CP0 and parties with empty partitions) so all parties execute the same collective steps.

## Mixed cohorts

Compute parties do not have to hold their partitions in the same representation. A *mixed cohort* arises, for example, when some parties call `encrypt()` while others keep plaintext rows, or when `A @ B.T` produces semi-encrypted partitions with differing blocks.

- **Preserving representations:** Element-wise ops, powers, products with a plaintext matrix, and sums within partitions preserve each party's representation (plaintext stays plaintext, encrypted stays encrypted).
- **Cross-partition products (`A.T @ B`, `A @ B.T`):** Any plaintext partitions in a mixed factor are encrypted with the public key for the product, and the result is encrypted.
- **Agreement rounds:** Because encrypted products refresh their operands (and refreshes require a council of compute parties), operations that may refresh (multiplications, powers, and matrix products) begin with a one-round agreement among compute parties on how each partition is held. Parties without ciphertexts run the others' HE steps on placeholders.
- **Zero-round ops:** Element-wise `+` and `-` on equal-sized partitions require no communication round.
- **Diagonal encoding (`ENC_DIAG`):** Diagonal-encoded partitions are stored by diagonals rather than rows. Any operation that would pad them to the largest row count or slice them back at unequal ratios raises `NotImplementedError` at every compute party.

## One-dimensional MPPs and sums

A 1-D `MPP` represents one of two shapes, distinguished by its lazy transpose flag:

- **Not transposed (a row held by one party):** Its ratios are one-hot at the holding compute party. Only that party holds the row; other compute parties hold nothing, and CP0 holds a zero placeholder of the row's length. `X[i]` returns this form.
- **Transposed (a column split across parties):** Its ratios are each party's segment length (`0` for an empty partition), and CP0 holds a placeholder of the total length. `X.T[j]` returns this form.

*(A 1-element vector held by one party with one-hot ratios behaves the same either way. `MPP(mpc, vector)` builds an untransposed 1-D `MPP` whose ratios are the parties' vector lengths; sums treat it, as well as `Sharetensor.to_mpp` results whose ratios sum to more than 1, as a column.)*

### Sums (`sum` and `dot`)

For a 2-D `MPP` `X` (whose partitions are rows as held):

| Expression | Sums across | Result |
|---|---|---|
| `X.sum(1)`, `X.T.sum(0)` | Within each partition (each row) | A column split with `X`'s ratios, in each party's representation (encrypted if semi-encrypted) |
| `X.sum(0)`, `X.T.sum(1)` | Across partitions (each column) | An encrypted row held by the hub (CP1), formed by adding each party's encrypted partial sums |

- A held row's sum stays with its holder as a length-1 row in the holder's representation.
- A column's sum becomes an encrypted length-1 column at the hub; [`broadcast`](#broadcasting) spreads it back over a column encrypted at every party (e.g., `v - v.sum(0)`).
- `.dot(axis)` computes `(x * x).sum(axis)`.
- **Synchronization:** Compute parties agree on partition states in one round, then sum locally. Summing along ciphertext rows refreshes once per row, so parties with fewer rows (or plaintext/empty partitions) execute the remaining refreshes on placeholders.

!!! warning "Unsupported sums (`NotImplementedError`)"
    If any compute party cannot compute a sum, `NotImplementedError` is raised at **every compute party** (CP0 has already returned its placeholder by then, so callers catching this error must not fall back to steps involving CP0). Unsupported cases:
    
    - Summing along the rows of a diagonal-encoded partition.
    - A skinny diagonal-encoded partition whose rows span multiple ciphertexts that cannot be folded.
    - Summing across partitions of a semi-encrypted tensor whose blocks are not column-wise.
    - Reducing as many storage rows as there are CKKS slots.

## Factory methods

| Method | Description |
|---|---|
| `MPP.enc(mpc, data, ratios=None)` | Create an encrypted partition with optional ratios |
| `MPP.collective_load(mpc, path, rows, cols, binary)` | Load partitioned matrix from per-party files |
| `MPP.rand(shape, distribution, mpc)` | Create a random partition |
| `MPP.like(other, arr)` | Create an `MPP` matching `other`'s structure |
| `MPP.uniform_ratios(size, n_parties)` | Generate evenly distributed partition ratios |
| `MPP.apply_ratios(ratios, target_size, approximate)` | Scale ratios proportionally |

## Properties and state queries

| Property / Method | Type | Description |
|---|---|---|
| `.shape` | `S` | Current shape (transposition-aware) |
| `.cohort_shape` | `S` | Collective shape across all parties |
| `.shape_local` | `S` | Alias for `.shape` |
| `.partition_shape` | `S` / `list[int]` | Raw local partition shape |
| `.ndim` | `int` | Number of dimensions |
| `.T` | `MPP` | Lazy transpose |
| `.I` | `MPP` | Identity matrix partition |
| `.local` | `ndarray` | Local plaintext data (requires `is_local()`) |
| `.modulus` | `mpc_uint` | MPC modulus |
| `.ratios` | `list[int]` | Partition row counts per party |
| `.has_partial_encryption()` | `bool` | Whether left/right encrypted blocks exist |
| `.has_unified_encryption()` | `bool` | Whether the full partition is encrypted |
| `.has_local_data()` | `bool` | Whether plaintext data is present |
| `.is_semi_encrypted()` | `bool` | Whether plaintext and ciphertext blocks are mixed |
| `.is_full_encrypted()` | `bool` | Whether the partition is fully encrypted |
| `.is_local()` | `bool` | Whether the partition is plaintext only |
| `.is_empty()` | `bool` | Whether no data is present |
| `.cohort_is_aligned()` | `bool` | Whether all parties have equal partition sizes |

## Operators

| Operator | Description |
|---|---|
| `a + b`, `a - b` | Secure element-wise addition / subtraction |
| `a * b` | Secure element-wise multiplication |
| `a @ b` | Secure matrix multiplication (see [Matrix products](#matrix-products)) |
| `a / b` | Division by a scalar |
| `a ** n` | Integer exponentiation |
| `-a` | Negation |
| `a > b`, `a < b` | Comparison against a public value (local if all partitions are in the clear; otherwise switches to MPC) |
| `a[i]`, `a[i] = v` | Indexing and slicing (see [Indexing and assignment](#indexing-and-assignment)) |
| `bool(a)` | Non-empty check |
| `len(a)` | Length of first dimension |

### Matrix products

`a @ b` chooses a multiplication strategy based on the operands' transpositions and encodings:

- **`A @ M` (`M` plaintext) and `A @ B.T`:** Multiplies each compute party's partition independently. At unequal ratios, partitions are padded to the largest row count and sliced back afterward.
- **`A.T @ B`:** Sums per-party products and splits the result by rows across compute parties (in HE for row-wise or column-wise sums; via MPC for diagonal-encoded sums).
- **`A @ B`:** Runs through MPC.
- **Column-wise first factor:** Multiplying a column-wise encrypted `A` by a plaintext matrix never chooses the diagonal-output kernel (because diagonal storage cannot be sliced by rows). Multiplying two encrypted factors *can* select that kernel and converts its diagonal result once through MPC (one round among compute parties) into row-wise partitions, or column-wise partitions when each party's output has fewer columns than rows, cutting uneven partitions to each party's row count on the shares.
- **Subsequent operations:** Column-wise partitions produced by `A.T @ B` (such as `X.T @ y`) compose normally into downstream products, item assignments, and ratio alignments.

### Indexing and assignment

Call `a[i]` and `a[i] = v` at every party with the same index. Negative indices count from the end; out-of-range indices raise `IndexError` and steps other than `1` raise `NotImplementedError` at every party.

- **Supported reads:** Rows (`a[i]`, `a[i:j]`), cells and column slices (`a[i, j]`, `a[rows, cols]`), a column of a transposed `MPP` (`a.T[j]`), and elements of a 1-D `MPP`.
- **Execution:** Each compute party slices its own rows regardless of representation (plaintext, row/column encrypted, semi-encrypted, or empty), holding one refresh council per call.
- **Assignments (`a[i] = v`):** `v` must match the target's row partitioning (`ValueError` otherwise). Plaintext values are encrypted into the target's layout where needed; 2-D values encrypted in the opposite layout (row-wise vs. column-wise) are converted through MPC at all compute parties.
- **Transposed reads:** On a transposed `MPP`, only `a.T[j]` and `a.T[rows, cols]` are implemented; row slices, other index pairs, and assignments raise an error.

!!! warning "Unsupported assignments (`NotImplementedError`)"
    The following raise `NotImplementedError` at every compute party:
    
    - Diagonal-encoded partitions.
    - Assigning a 1-D value (a row) encrypted in a different layout than the target.
    - Assigning a cell, column range, or encrypted value into a semi-encrypted target (or an encrypted element into its plaintext block).
    - Assigning a semi-encrypted value into a target that is not semi-encrypted or has different blocks.

## Reveal and encryption

| Method | Description |
|---|---|
| `.encrypt()` | Encrypt local plaintext rows (`ENC_ROW`, or `ENC_COL` if lazily transposed) uniformly across all parties |
| `.reveal()` | Reveal the full tensor securely to all compute parties |
| `.reveal_local()` | Decrypt and return only this party's partition (including semi-encrypted blocks) |
| `.level()` | Minimum encryption level across ciphertexts |
| `.unify_encryption(transposed=-1)` | Consolidate local data into one `Ciphertensor` |

- **`.reveal_local()`:** Must be called at every compute party, as all compute parties participate in decryption regardless of what each holds. CP0 receives a placeholder.
- **`.unify_encryption(transposed=-1)`:** Concatenates semi-encrypted blocks (and any plaintext block) in the blocks' layout, or encrypts a 2-D plaintext partition row-wise (`transposed=1` for column-wise, as agreed by the parties).

## Distributed operations

| Method | Description |
|---|---|
| `.collect()` | Gather encrypted partitions from all parties |
| `.collect_and_execute_at(target_pid, op)` | Execute a collective operation at `target_pid` |
| `.aggregate()` | Aggregate into an aligned uniform partition |
| `.aggregate_at(target_pid)` | Aggregate all shares at `target_pid` |
| `.join()` | Combine the cohort into one encryption at every compute party (see [Joining](#joining)) |
| `.join_at(target_pid)` | Join the cohort at `target_pid` |
| `.broadcast_from(source_pid)` | Broadcast a partition from `source_pid` |
| `.broadcast(target)` | Spread an encrypted 1-element column across `target`'s partitions (see [Broadcasting](#broadcasting)) |
| `.align_ratios(ratios, force)` | Rebalance rows to new `ratios` under encryption (see [Aligning ratios](#aligning-ratios)) |
| `.sum(axis)` | Sum along `axis` (see [One-dimensional MPPs and sums](#one-dimensional-mpps-and-sums)) |
| `.dot(axis)` | Compute `(x * x).sum(axis)` |

### Joining

`.join()` gathers the entire cohort into a single `Ciphertensor` at every compute party:

- For a 2-D `MPP`, compute parties agree on their partition states in one round; plaintext partitions are encrypted in the layout of the encrypted partitions (or row-wise if none are encrypted), allowing transposed column-wise partitions to join cleanly.
- Differing encrypted layouts or diagonal storage raise an error at every compute party (after CP0 has already returned).
- A 1-D vector's parts join with their transposed flags cleared.

### Broadcasting

`.broadcast(target)` replicates a length-1 encrypted column across a transposed, encrypted `MPP` `target`:

- Every compute party's partition in `target` must hold at least 2 elements, and partition lengths must either all be multiples of the slot count or none.
- Element-wise operations where one 1-D operand has ratios summing to `1` invoke this automatically.
- Unsupported targets (a held row such as a column sum, a non-transposed target, partitions under 2 elements, mixed slot-multiple lengths, or plaintext partitions at any party) raise `NotImplementedError` at every party after a one-round check involving CP0. Element-wise operations between a 2-D and a 1-D `MPP` do not compile.

### Aligning ratios

`.align_ratios(ratios, force)` moves rows (or column values) to match new partition `ratios` while staying encrypted:

1. Compute parties agree on one layout in a single round (plaintext partitions are encrypted in the encrypted parties' layout, or row-wise if none are encrypted).
2. All partitions are sent to the party holding the most rows.
3. Row-wise partitions are joined and re-split by whole rows with no HE ops; column-wise partitions and column segments are re-packed via masked moves and refreshed in one council across compute parties.
4. Each party receives its new partition. Every party (including CP0) finishes with the updated `ratios` and `_transposed`.

Differing encrypted layouts and diagonal-encoded partitions raise an error at every compute party.

## Shape manipulation

| Method | Description |
|---|---|
| `.expand_dims(axis=0)` | Insert a dimension of size `1` |
| `.extend(other)` | Concatenate partitions |
| `.pad_with_value(val, size, axis, ...)` | Append `size` columns of `val` to every party's rows (or `axis=0` when transposed) in each party's representation |
| `.erase_element(index)` | Remove element at `index` |
| `.filter(mask)` | Boolean mask filtering |
| `.cohort_filter(mask)` | Filter across cohort and adjust ratios |
| `.hstack(other)` | Horizontal concatenation |
| `.local_broadcast(target_shape)` | Broadcast a single element locally to `target_shape` |
| `.replicate(new_size)` | Replicate elements up to `new_size` |
| `.actual_transpose()` | Materialize transpose (vs. lazy `.T`) |
| `.actual_itranspose()` | In-place actual transpose |
| `.getitem_local(index)` | Local indexing on plaintext data |
| `.slice_local(idx, ...)` | Local slicing on transposed encrypted data |
| `.rotate_local(i, ...)` | Local rotation on transposed data |

## Protocol switching

| Method | Description |
|---|---|
| `.via_mpc(fn, *args)` | Convert to `Sharetensor`, run `fn`, and convert back |
| `.sign(*args)` | Secure sign function |

!!! info "Automatic MPC switching"
    Comparisons (`>`, `<`) and cross-partition matrix products switch via MPC automatically. Plaintext matrix products (`MPP @ ndarray`) can also switch when `AllowMPCSwitch` is active. See [Automatic switching](../guides/switching.md#automatic-switching).

## Conversion and creation

| Method | Description |
|---|---|
| `.astype(T)` | Cast to another `dtype` |
| `.to_fp()` | Convert to fixed-point representation |
| `.copy()` | Deep copy all components |
| `.set(other)` | Copy state from another `MPP` |
| `.zeros(shape)` / `.zeros()` | Zero tensor |
| `.ones(...)` | Ones tensor |
| `.rand(distribution, ...)` | Random partition |
| `.get_matmul_cost(other)` | Estimate matrix multiplication cost |
| `.get_relative_indices()` | Local partition start/end indices |
