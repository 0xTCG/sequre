# Multiparty-type internals

`MPU`, `MPP` and `MPA` present one tensor to your program while each party holds only its part of it. This page
describes what each party holds and how the parties stay in step. The user-facing behaviour is in the
[MPU](../api/mpu.md), [MPP](../api/mpp.md) and [MPA](../api/mpa.md) references.

## What an `MPP` holds

| Field | Description |
|---|---|
| `_mpc` | Reference to the MPC instance |
| `_ratios` | List of per-party row counts |
| `_local_data` | This party's local plaintext rows |
| `_encryption_unified` | Encrypted version of the local data (`Ciphertensor[Ciphertext]`) |

A partition starts in the clear at its owner. An operation that needs it encrypted encrypts it under the collective
key and keeps the ciphertexts beside or instead of the plaintext. A product of two partitioned tensors can leave a
partition *semi-encrypted*: some blocks as ciphertexts, the rest in the clear.

The trusted dealer holds a zero-filled placeholder of the right shape, so that it can make the same calls.

## What an `MPA` holds

| Field | Description |
|---|---|
| `_mpc` | Reference to the MPC instance |
| `_plain` | Plaintext share (ndarray) |
| `_encryption` | Per-party encrypted share (`Ciphertensor`) |
| `_aggregate` | Aggregated (summed) encrypted ciphertext |

An `MPA` may hold any of the three at once. The plaintext share and its encryption are per party; the aggregate is
the encrypted sum of all shares, held as the *same* ciphertexts at every compute party. Operations keep the copies
of an aggregate identical, and a refresh of an aggregate bootstraps each ciphertext once for every party.

Holding the aggregate beside the shares is redundant on purpose: operations use whichever form serves them, and
rebuild the other with `encrypt()` or `aggregate()` when it is needed.

## What an `MPU` holds

An `MPU` holds an `MPP` and an `MPA`, exactly one of which is set (`is_mpp()`, `is_mpa()`). Its methods forward to
the one that is set, and some operations change which one that is: a sum across the partitions of an `MPP` yields an
`MPA`.

## Keeping the parties in step

The parties run the same program, but they do not hold the same things: one partition may be in the clear and
another encrypted, one may be empty, and the dealer holds none. Three mechanisms keep them performing the same
collective steps:

- **Placeholders.** A party that has nothing to contribute to a collective step, the dealer or a party with an empty
  partition, takes the step on a placeholder.
- **Agreement rounds.** Before an operation whose steps depend on how the partitions are held, the compute parties
  tell one another, in one round, whether theirs is in the clear or encrypted. All of them then follow the same path.
  Comparisons include the dealer in this round, because the dealer takes part in the MPC path.
- **Refresh councils.** Ciphertexts are refreshed collectively, so every compute party must hold the same number of
  refreshes. An operation that may refresh has every party hold one council, whatever it holds.

The rules for partitions held differently by different parties are under
[Mixed cohorts](../api/mpp.md#mixed-cohorts).

## Comparisons

The exception is an MPP (or a partition-mode MPU) that every compute party holds in the clear. There each compute party compares its own partition locally, the result stays in the clear at its owner, and the trusted dealer takes no part. The trusted dealer cannot see how the compute parties hold an MPP, so every comparison starts with one round among all parties, CP0 included, to agree on the path. Call comparisons at every party. An MPP that some compute parties hold encrypted and others in the clear goes through MPC as a whole.

## Products with a plaintext matrix

MPP and MPA products with a plaintext matrix take the via-MPC path under `AllowMPCSwitch` too, for the whole tensor at once:

- **MPP @ ndarray:** switching converts every partition's rows and multiplies them in MPC, while the HE path runs each compute party's product on its own partition at the same time (the partitions padded to the most rows). So the estimator compares the via-MPC cost of all the rows with the cheapest HE kernel on the largest partition, from the public ratios and shapes. When the via-MPC path wins, every party, CP0 included, takes one more round to find out whether the compute parties hold their partitions encrypted: only then does the MPP switch, at every party and with empty partitions joining in. Partitions held in the clear multiply locally.
- **MPA @ ndarray:** an MPA held as an aggregate, or as encrypted shares, converts once (the aggregate's common ciphertexts, or the sum of the shares) and comes back as an aggregate. It is costed like a row-wise `Ciphertensor` of the MPA's shape, with the same extra round. An MPA that keeps its shares in the clear multiplies them locally.

Each partition's own product never switches on its own: that would need the trusted dealer, which takes no part in it.

## Conversions to shares

The shares that `MPP.to_sharetensor` and `MPA.to_sharetensor` return are fixed point whatever the dtype: partitions switched from MHE come out fixed point, and integer partitions held in the clear are scaled to match, so that every party (the trusted dealer included) takes the same fixed-point steps. Integer values must therefore fit the fixed-point range, $|x| < 2^{k-f-1}$ (2^31 by default).

[Shechi runtime](shechi-runtime.md#conversions-of-the-secure-types) lists the conversion methods.

## Steps that go through MPC

Besides comparisons, these operations convert to shares and back on their own.

Ciphertensor layout changes:

- `actual_transpose(mpc)` — when a non-diagonal ciphertensor needs an actual (non-lazy) transpose
- `diagonal_contig(mpc)` — converting to diagonal-contiguous encoding from ciphertext form
- `get_actual(mpc)` / `iget_actual(mpc)` — resolving pending transposition or diagonality

Products of two partitioned tensors:

- `_matmul_case_ntnt` — non-transposed × non-transposed with a switching path
- `_matmul_case_tt` — transposed × transposed with a switching path
