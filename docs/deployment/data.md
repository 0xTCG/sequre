# Data in and out

A secure computation is only as private as the way data enters it and the way results leave it. This page lists
the ways in and the ways out, and what each one discloses.

## Loading inputs

| What you have | Call | Who must hold the data |
|---|---|---|
| A file at each compute party | `MPU.collective_load(...)`, `Sharetensor.collective_load(...)` | Each party, its own file |
| Rows in memory at each compute party | `MPU(mpc, my_rows, "partition")` | Each party, its own rows |
| A value at one party | `Sharetensor.enc(mpc, value, pid, mpc.default_mpc_modulus)` | Party `pid` |
| A value in the program itself | `Sharetensor.enc(mpc, value)` | The dealer, which shares its copy |
| A public value | Use it as it is | Every party, identically |

**Files** are the usual way in a deployment. Each compute party keeps a matrix in a binary or text file and all
parties call `collective_load`. [Tutorial 4](../tutorials/loading-private-data.md) shows the formats and the call.

**Rows in memory** work the same once you have them as an array, for example read through
[Python](../guides/python-interop.md). The dealer passes zeros of the shape a compute party would pass.

**A value at one party** is shared from that party. The other parties make the same call with a placeholder of the
same shape; their values are ignored.

**A value in the program** is known to every party that has the program, the dealer included. The dealer's copy is
the one that is shared; what the compute parties pass in its place is ignored. Use this form for constants and test
data only.

**Public values** are ordinary numbers and arrays. Every party must compute with the same ones. For public random
values, such as initial weights or a random projection, draw inside `mpc.randomness.global_stream()`, which gives
every party the same stream.

## Data locality

- **A partition-mode `MPU`** keeps each party's rows in the clear on that party's machine. Rows leave it only as
  ciphertexts under the collective key, or as shares.
- **A `Sharetensor`** gives every compute party one share of every value. No machine holds a value in the clear.
- **The dealer** holds no data in either case.

## Revealing outputs

Nothing leaves a secure type until the program reveals it.

| Call | Who learns what |
|---|---|
| `x.reveal(mpc)` on a `Sharetensor` | Every compute party: the value |
| `x.reveal(mpc)` on an `MPU` | Every compute party: the whole tensor |
| `x.reveal_local()` on an `MPU` | Each compute party: its own partition or share. An additive tensor that exists only as an encrypted sum has no shares: every compute party then learns the value |

The dealer learns none of these. One lower-level call differs: `mpc.comms.reveal_to_all` opens a value to every
party, the dealer included. The [security model](../security/security-model.md#what-each-reveal-discloses) has the
complete table, including the decryption calls.

A reveal returns an ordinary array at each compute party. Print it or write it to a file there. `write_ndarray`
from `sequre.utils.io` writes the same formats that `collective_load` reads.

## Reveal with care

- **Reveal the answer, not the path to it.** Model coefficients or a summary statistic, not the intermediate
  tensors.
- **Reveal aggregates over many records.** A result about one record is that record.
- **Mind small groups.** With two compute parties, a revealed sum together with one's own input gives the other
  party's input. That is inherent to revealing a sum.
- **Use `reveal_local`** on a partition-mode tensor when each party should see only the part of a result that
  concerns its own rows.
- **Keep `@debug` away from real data.** Its checks reveal every value they compare. See
  [Debugging](../guides/debugging.md).
