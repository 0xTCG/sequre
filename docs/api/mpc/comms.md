# Communication

_Defined in `stdlib/sequre/mpc/comms.codon`_

`mpc.comms` handles point-to-point messaging, collective operations, secret sharing, and reveals over TLS-encrypted channels (or local UNIX sockets). Every other module communicates through it.

## Fields

| Field | Type | Description |
|---|---|---|
| `pid` | `int` | This party's ID |
| `hub_pid` | `int` | Hub party ID for aggregation (default: `1`) |
| `number_of_parties` | `int` | Total number of parties (including CP0) |
| `local` | `bool` | Whether running in local (`AF_UNIX`) socket mode |
| `detach_dealer` | `bool` | If `True`, buffer dealer messages instead of sending immediately |

## Point-to-point communication

| Method | Signature | Description |
|---|---|---|
| `send` | `(data, to_pid)` | Serialize and send `data` to `to_pid` |
| `receive[T]` | `(from_pid)` | Receive and deserialize data of type `T` from `from_pid` |
| `send_as_jar` | `(data, to_pid)` | Serialize and send `data` with a size prefix |
| `receive_as_jar[T]` | `(from_pid)` | Receive size-prefixed data and deserialize as `T` |
| `send_jar_size` | `(data, to_pid)` | Send only the serialized byte size of `data` |
| `receive_jar_size` | `(from_pid)` | Receive a serialized byte size (`int`) |

## Revealing and reconstruction

| Method | Signature | Description |
|---|---|---|
| `reveal` | `(value, modulus)` | Reconstruct a secret-shared value (all compute parties learn the result) |
| `reveal_at` | `(value, target_pid, modulus)` | Reconstruct a secret-shared value at `target_pid` only |
| `reveal_no_mod` | `(value)` | Reconstruct without modular reduction |
| `reveal_to_all` | `(value, modulus)` | Reconstruct and also disclose to the trusted dealer |

## Secret sharing

| Method | Signature | Description |
|---|---|---|
| `share_from` | `(data, source_pid, modulus)` | Generate additive shares of `data` held by `source_pid` |
| `share_from_trusted_dealer` | `(data, modulus)` | Generate additive shares of `data` held by CP0 |

## Collective operations

| Method | Signature | Description |
|---|---|---|
| `collect[T]` | `(value, include_trusted_dealer=False, exclude_parties=Set[int]())` | All-to-all gather across participating parties |
| `collect_at[T]` | `(value, target_pid)` | Gather values at `target_pid` |
| `broadcast_from[T]` | `(value, source_pid)` | One-to-all broadcast from `source_pid` |
| `send_to_all_from` | `(value, source_pid, include_trusted_dealer=False)` | Send a value from `source_pid` to all others |
| `is_broadcast` | `(value)` | Gather a boolean from all parties, AND-reduce, and broadcast the result |
| `sync_parties` | `(lite=True, include_trusted_dealer=True)` | Barrier across parties; also verifies global PRG stream alignment |

**Notes on `sync_parties`:**

- Without consuming randomness, `sync_parties` checks that every participating party's global PRG stream is at the same position; if any party drifted, it fails with an `"out of sync"` error after the exchange.
- When `include_trusted_dealer=False`, CP0 returns immediately and may skip the call.

## Dealer buffer management

| Method | Signature | Description |
|---|---|---|
| `flush` | `(to_pid, jar, pickle_size)` | Send or buffer a serialized message |
| `flush_dealer_buffers` | `()` | Flush all buffered dealer messages in parallel |

## Utilities

| Method | Signature | Description |
|---|---|---|
| `print_fp` | `(value, modulus, debug=False, message="")` | Reveal and print a fixed-point value as a float (debug helper) |
| `sequential` | `(func, skip_dealer, *args, **kwargs)` | Run `func` sequentially at each party in PID order |
| `clean_up` | `()` | Close all sockets |
| `reset_stats` | `()` | Reset communication counters |
| `print_stats` | `(file_stream=None)` | Print communication stats (bytes sent, rounds, etc.) |
