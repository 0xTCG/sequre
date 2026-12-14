# Randomness

_Defined in `stdlib/sequre/mpc/randomness.codon`_

`mpc.randomness` manages each party's pseudorandom generator (PRG) streams.

## PRG streams

Every party maintains three kinds of PRG stream, seeded fresh on every run:

- **Private stream** (key: `mpc.pid`): Seeded from OS randomness and known only to this party.
- **Pairwise streams** (key: peer's `pid`): One stream per peer, seeded with a pairwise seed exchanged at startup.
- **Global stream** (key: `-1`): Seeded from a seed broadcast by CP0 at startup and shared by every party (`with randomness.global_stream():`).

Only one stream is live at a time, and generic draws (`rand`, `prg.random()`, etc.) read from it. Outside any context switch, the private stream is live.

### Nesting stream switches

Stream switches nest:

- Entering `with randomness.seed_switch(p):` makes stream `p` live; exiting restores the previously active stream, and every stream resumes where it left off. Switching to the already-live stream continues it.
- Prefer the `with` statement over manual `switch_seed`/`restore_seed` calls: `with` cleans up on exceptions and detects unclosed inner switches (`ValueError`).

### Which stream a draw uses

- **Protocol secrets (explicit stream):** Protocols explicitly select their stream regardless of which stream is live. Dealer masks and switching masks read from the party's private stream; pairwise agreements read from pairwise streams; HE masks read from Lattiseq's generators. Calling a protocol inside `global_stream()` therefore keeps all protocol secrets private.
- **User and model draws (live stream):** `randomize_weights`, `Sequential.compile`, `Sharetensor.rand`, MI imputation noise, and your own draws read from the currently live stream.
- **Exception (`MPA.rand`):** `MPA` random data is public and always draws from the global stream (as do `MPU`'s default additive `rand`, and initial weights/noise on `MPA`-backed data).

!!! tip "Keeping parties aligned"
    Wrap draws that every party must match (such as public test data or shared initial weights) in `with mpc.randomness.global_stream():` at **every** party, including CP0. Skipping CP0 or diverging across parties causes `sync_parties` to fail with an out-of-sync error.

## Fields

| Field | Type | Description |
|---|---|---|
| `pid` | `int` | This party's ID |
| `live` | `int` | Key of the currently active stream |
| `prg_states` | `dict[int, tuple[array[u32], int]]` | Saved states of inactive streams (`-1`: global, `pid`: private, others: pairwise) |
| `other_seeds` | `dict[int, seed_t]` | Pairwise seeds shared with each peer |
| `global_seed` | `seed_t` | Global seed broadcast by the trusted dealer |

## Methods

| Method | Signature | Description |
|---|---|---|
| `seed_switch` | `(pid)` | Context manager: switch to stream `pid` inside the block (nestable) |
| `global_stream` | `()` | Context manager: switch to the global stream (`seed_switch(-1)`) |
| `private` | `()` | Context manager: switch to this party's private stream |
| `switch_seed` | `(pid)` | Push a switch to stream `pid` (pair with `restore_seed(pid)`) |
| `restore_seed` | `(pid)` | Pop the innermost switch, verifying it matches `pid` (`ValueError` otherwise) |
| `freeze_seed` | `(pid)` | Switch to stream `pid` and save its position (only `pid = -1` allowed) |
| `unfreeze_seed` | `(pid)` | Rewind stream `pid` to the position saved by `freeze_seed(pid)` |
| `get_state` | `()` | Return a copy of the live stream's state |
| `set_state` | `(state)` | Restore the live stream's state from a copy |
| `stream_digest` | `(pid)` | Return a non-consuming digest of stream `pid`'s position |
| `reset_seed` | `(pid, seed)` | Re-seed stream `pid` (leaves the live stream unchanged unless it is `pid`) |
| `reset_global_seed` | `()` | Rewind the global stream to its startup seed across all parties |
| `reset_streams` | `()` | Re-seed all streams from current seeds (startup only; no switch may be open) |

### Rewinding the global stream

Use `freeze_seed(-1)` / `unfreeze_seed(-1)` or `reset_global_seed()` when you want multiple operations to draw identical public randomness, such as shuffling `X` and `y` identically or initializing a plaintext and a secure model with the same weights:

```python
mpc.randomness.freeze_seed(-1)
prg.shuffle(X)
mpc.randomness.unfreeze_seed(-1)   # rewinds to the frozen position
prg.shuffle(y)
mpc.randomness.restore_seed(-1)    # keeps draws since last unfreeze
```

!!! danger "Never rewind private or pairwise streams"
    Rewinding a stream used by protocols causes masks to be reused, and opening two values under the same mask leaks their difference. `freeze_seed` raises `ValueError` for any `pid != -1`.
