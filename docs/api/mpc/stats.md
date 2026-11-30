# Statistics

`mpc.stats` counts operations, rounds and bytes. [`mpc.stats_log`](index.md#mpcstats_logmsg-file_path-mode-file_only)
prints them for a block; see [Performance](../../guides/performance.md#measure-first).

_Defined in `stdlib/sequre/mpc/stats.codon`_

Tracks all MPC and MHE operation counters and communication metrics. Automatically updated by all sub-modules.

## Security counters

| Field | Type | Description |
|---|---|---|
| `secure_add_count` | `int` | Secure additions |
| `secure_sub_count` | `int` | Secure subtractions |
| `secure_mul_count` | `int` | Secure multiplications |
| `secure_matmul_count` | `int` | Secure matrix multiplications |
| `secure_matmul_complexity` | `int` | Cumulative matrix multiplication complexity |
| `secure_pow_count` | `int` | Secure exponentiation operations |
| `secure_bootstrap_count` | `int` | HE collective bootstrapping operations |
| `secure_rescale_count` | `int` | HE rescale operations |
| `secure_mhe_mpc_switch_count` | `int` | MHE → MPC switches (E2S, ciphertext count) |
| `secure_mpc_mhe_switch_count` | `int` | MPC → MHE switches (S2E, ciphertext count) |

## Communication counters

| Field | Type | Description |
|---|---|---|
| `bytes_sent` | `int` | Total bytes transmitted |
| `send_requests` | `int` | Total send operations |
| `receive_requests` | `int` | Total receive operations |
| `rounds` | `int` | Communication rounds |

## Arithmetic counters

| Field | Type | Description |
|---|---|---|
| `partitions_count` | `int` | Beaver partitions performed |
| `reconstructs_count` | `int` | Beaver reconstructions performed |

## Fixed-point counters

| Field | Type | Description |
|---|---|---|
| `truncations_count` | `int` | Fixed-point truncations |

## Methods

| Method | Signature | Description |
|---|---|---|
| `reset_stats` | `()` | Reset all counters |
| `print_stats` | `(msg="", file_stream=None, file_only=False)` | Print all stats with an optional label |
| `reset_security_stats` | `()` | Reset security counters only |
| `print_security_stats` | `(file_stream=None, file_only=False)` | Print security stats only |
| `reset_comms_stats` | `()` | Reset communication counters only |
| `print_comms_stats` | `(file_stream=None, file_only=False)` | Print communication stats only |
| `reset_arithmetic_stats` | `()` | Reset arithmetic counters only |
| `print_arithmetic_stats` | `(file_stream=None, file_only=False)` | Print arithmetic stats only |
| `reset_fp_stats` | `()` | Reset fixed-point counters only |
| `print_fp_stats` | `(file_stream=None, file_only=False)` | Print fixed-point stats only |
| `copy` | `()` | Return a copy of the current stats |
| `__iadd__` | `(other)` | Accumulate another `MPCStats` into this one |
