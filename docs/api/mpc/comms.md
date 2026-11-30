# Communication

`mpc.comms` sends, receives, shares and reveals. Every other module talks through it.

_Defined in `stdlib/sequre/mpc/comms.codon`_

Network communication layer for MPC. Handles point-to-point messaging, collective operations, and secret sharing over TLS-encrypted channels.

## Fields

| Field | Type | Description |
|---|---|---|
| `pid` | `int` | This party's ID |
| `hub_pid` | `int` | Hub party for aggregation (default: 1) |
| `number_of_parties` | `int` | Total number of parties (including trusted dealer) |
| `local` | `bool` | Whether running in local (AF_UNIX socket) mode |
| `detach_dealer` | `bool` | If `True`, dealer messages are buffered instead of sent immediately |

## Point-to-point communication

| Method | Signature | Description |
|---|---|---|
| `send` | `(data, to_pid)` | Send (serialize) data to a specific party |
| `receive[T]` | `(from_pid)` | Receive and deserialize data of type `T` from a party |
| `send_as_jar` | `(data, to_pid)` | Serialize and send data to a specific party with size prefix |
| `receive_as_jar[T]` | `(from_pid)` | Receive size-prefixed data and deserialize as type `T` |
| `send_jar_size` | `(data, to_pid)` | Send only the serialized size of data |
| `receive_jar_size` | `(from_pid)` | Receive only a serialized size (returns `int`) |

## Revealing / reconstruction

| Method | Signature | Description |
|---|---|---|
| `reveal` | `(value, modulus)` | Reconstruct a secret-shared value (all compute parties learn the result) |
| `reveal_at` | `(value, target_pid, modulus)` | Reconstruct a secret-shared value only at a specific party |
| `reveal_no_mod` | `(value)` | Reconstruct without modular reduction |
| `reveal_to_all` | `(value, modulus)` | Reconstruct and additionally share result with the trusted dealer |

## Secret sharing

| Method | Signature | Description |
|---|---|---|
| `share_from` | `(data, source_pid, modulus)` | Generate additive shares of `data` from a specific party |
| `share_from_trusted_dealer` | `(data, modulus)` | Generate additive shares of `data` from the trusted dealer (CP0) |

## Collective operations

| Method | Signature | Description |
|---|---|---|
| `collect[T]` | `(value, include_trusted_dealer=False, exclude_parties=Set[int]())` | All-to-all gather: each party sends its value and receives values from all others |
| `collect_at[T]` | `(value, target_pid)` | Gather values at a single target party |
| `broadcast_from[T]` | `(value, source_pid)` | One-to-all broadcast from a source party |
| `send_to_all_from` | `(value, source_pid, include_trusted_dealer=False)` | Send a value from one party to all others |
| `is_broadcast` | `(value)` | Broadcast a boolean consensus: collect, AND-reduce, and broadcast result |
| `sync_parties` | `(lite=True, include_trusted_dealer=True)` | Barrier across the parties. Also checks that every party's global PRG stream is at the same point: otherwise it fails ("out of sync") at every party taking part, after the exchange. Draws nothing. Without the dealer, CP0 takes no part (it returns at once, and may skip the call) |

## Dealer buffer management

| Method | Signature | Description |
|---|---|---|
| `flush` | `(to_pid, jar, pickle_size)` | Send or buffer a serialized message |
| `flush_dealer_buffers` | `()` | Flush all buffered dealer messages at once (parallel) |

## Utilities

| Method | Signature | Description |
|---|---|---|
| `print_fp` | `(value, modulus, debug=False, message="")` | Reveal and print a fixed-point value as a float (debug helper) |
| `sequential` | `(func, skip_dealer, *args, **kwargs)` | Execute `func` sequentially at each party (ordered by PID) |
| `clean_up` | `()` | Close all sockets |
| `reset_stats` | `()` | Reset communication counters |
| `print_stats` | `(file_stream=None)` | Print communication stats (bytes sent, rounds, etc.) |
