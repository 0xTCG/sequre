# Multiparty-type internals

`MPU`, `MPP`, and `MPA` present a single logical tensor to your program while each party holds only its own piece. This page explains how each type stores its data and how parties stay synchronized. For the public API, see [MPU](../api/mpu.md), [MPP](../api/mpp.md), and [MPA](../api/mpa.md).

## What an `MPP` holds

| Field | Description |
|---|---|
| `_mpc` | Reference to `MPCEnv` |
| `_ratios` | List of per-party row counts |
| `_local_data` | This party's local plaintext rows |
| `_encryption_unified` | Encrypted local partition (`Ciphertensor[Ciphertext]`) |

A partition begins in plaintext at its owning party. Operations that need encryption encrypt it under the collective key, keeping ciphertexts alongside or instead of the plaintext. Cross-partition products can also leave a partition *semi-encrypted* (some blocks encrypted, others plaintext).

The trusted dealer (CP0) holds a zero-filled placeholder of the appropriate shape so it can issue identical collective calls.

## What an `MPA` holds

| Field | Description |
|---|---|
| `_mpc` | Reference to `MPCEnv` |
| `_plain` | Local plaintext share (`ndarray`) |
| `_encryption` | Per-party encrypted share (`Ciphertensor`) |
| `_aggregate` | Summed encrypted ciphertext |

An `MPA` can hold any combination of these three fields simultaneously:

- `_plain` and `_encryption` represent per-party shares.
- `_aggregate` is the encrypted sum of all shares, held as **identical ciphertexts** at every compute party. Operations preserve this identity, so a refresh of an aggregate bootstraps each ciphertext once for all parties.

Keeping `_aggregate` alongside shares is intentionally redundant: each operation uses whichever form is cheapest and rebuilds the other via `encrypt()` or `aggregate()` only when needed.

## What an `MPU` holds

An `MPU` wraps an `MPP` and an `MPA`, with exactly one active (`is_mpp()` / `is_mpa()`). Operations dispatch to the active representation and can switch modes when appropriate (for example, summing an `MPP` across partitions produces an `MPA`).

## Keeping the parties in step

Even though all parties run the same program, they may hold different representations (plaintext at one party, encrypted at another, empty at a third, and placeholders at CP0). Three mechanisms keep collective calls aligned:

- **Placeholders:** Any party with nothing to contribute (CP0 or a compute party with an empty partition) executes the collective step on a zero placeholder.
- **Agreement rounds:** Before operations whose execution depends on representation (encryption vs. plaintext), compute parties exchange one round of flags so every party follows the same code path. Comparisons include CP0 in this round because CP0 participates in MPC comparisons.
- **Refresh councils:** Because CKKS bootstrapping is collective, every compute party must enter the same number of refresh councils. Operations that may refresh run a single council across all compute parties regardless of what each holds.

See [Mixed cohorts](../api/mpp.md#mixed-cohorts) for exact rules when partitions differ.

## Comparisons

Comparisons on a partition-mode `MPP`/`MPU` stay local when **every compute party** holds its partition in the clear: each owner compares its own rows, keeping results plaintext with no CP0 involvement.

Because CP0 cannot see how compute parties hold an `MPP`, every comparison begins with one agreement round across **all** parties (CP0 included). If any compute party holds encrypted data (a mixed or encrypted cohort), the entire tensor switches to MPC for the comparison. Always call comparisons at every party.

## Products with a plaintext matrix

When `AllowMPCSwitch` is active, `MPP @ ndarray` and `MPA @ ndarray` also consider switching via MPC for the whole tensor:

- **`MPP @ ndarray`:**
    - Switching converts every partition's rows and multiplies in MPC; the HE path runs each compute party's partition in parallel (padded to the largest partition's row count).
    - The cost estimator compares the via-MPC cost of all rows against the cheapest HE kernel on the largest partition using only public shapes and ratios.
    - If via-MPC wins, all parties (including CP0) take one extra round to check whether compute parties actually hold encrypted partitions. Plaintext partitions still multiply locally; encrypted ones switch across all parties (empty partitions included).
- **`MPA @ ndarray`:**
    - Costed like a row-wise `Ciphertensor` of the same shape, with the same extra check round.
    - An `MPA` held as an aggregate or encrypted shares switches once (using the aggregate's shared ciphertexts, or summing shares first) and returns an aggregate; plaintext shares multiply locally.

*(A single partition's own product never switches via MPC independently because CP0 does not participate in per-partition products.)*

## Conversions to shares

`MPP.to_sharetensor` and `MPA.to_sharetensor` always return **fixed-point** `Sharetensor`s regardless of input `dtype`: encrypted partitions decode to fixed point, and plaintext integer partitions are scaled to match so all parties (including CP0) execute identical fixed-point steps. Integer inputs must therefore fit the fixed-point range ($\lvert x \rvert < 2^{K - F - 1}$, i.e., $2^{31}$ by default).

See [Conversions of the secure types](shechi-runtime.md#conversions-of-the-secure-types) for the full list.

## Steps that go through MPC

Besides comparisons and cost-selected plaintext products, these operations switch to shares and back automatically:

- **Ciphertensor layout changes:**
    - `actual_transpose(mpc)` — materializing a lazy transpose on a non-diagonal `Ciphertensor`.
    - `diagonal_contig(mpc)` — converting encrypted data into diagonal-contiguous encoding.
    - `get_actual(mpc)` / `iget_actual(mpc)` — resolving pending transposition or diagonality.
- **Cross-partition matrix products:**
    - `_matmul_case_ntnt` — non-transposed × non-transposed `MPP` product.
    - `_matmul_case_tt` — transposed × transposed `MPP` product.
