# The `mpc` environment

_Defined in `stdlib/sequre/mpc/env.codon`_

`MPCEnv[TP]` is the runtime of a party: its identity, its connections and random streams, and the protocols,
grouped in modules. Every secure function receives it as its first argument, `mpc`.

## Getting one

You do not construct an `MPCEnv`. The [`@main`](../decorators.md#main) decorator creates it for the party and
passes it to your entry function:

```python
from sequre import main, Sharetensor

@main
def run(mpc):
    x = Sharetensor.enc(mpc, 42)
    print(x.reveal(mpc))

run()
```

## Type parameter

| Parameter | Description |
|---|---|
| `TP` | Unsigned integer type for MPC arithmetic (default: `mpc_uint` = `UInt[192]`) |

## Fields

| Field | Type | Description |
|---|---|---|
| `pid` | `int` | This party's ID (0 = trusted dealer, 1..N = compute parties) |
| `local` | `bool` | Whether running in local (forked) mode |
| `default_mpc_modulus` | `TP` | Default modulus for MPC arithmetic: the ring $2^L$, or the field $2^L - c$ with `--use-field` |
| `default_ciphertensor_encoding` | `str` | Default encoding for ciphertensors |
| `default_allow_mpc_switch` | `bool` | Whether automatic MPC ↔ MHE switching is enabled |
| `default_allow_diagonal_results` | `bool` | Whether a matrix product may take a kernel whose result is diagonal-encoded; `True` by default. See [Ciphertensor internals](../../developers/ciphertensor-internals.md#matrix-products) |
| `stats` | `MPCStats` | Operation counters and byte-transfer tracking. See [`stats`](stats.md) |
| `randomness` | `MPCRandomness` | PRG streams and seed management. See [`randomness`](randomness.md) |
| `comms` | `MPCComms[TP]` | Network I/O (send, receive, reveal, broadcast). See [`comms`](comms.md) |
| `arithmetic` | `MPCArithmetic[TP]` | Beaver-triple multiplication and partitioning. See [`arithmetic`](arithmetic.md) |
| `polynomial` | `MPCPolynomial[TP]` | Lagrange interpolation, polynomial evaluation. See [`polynomial`](arithmetic.md#mpcpolynomial) |
| `boolean` | `MPCBoolean[TP]` | Bit decomposition, boolean circuits. See [`boolean`](boolean.md) |
| `bitwise` | `MPCBitwise[TP]` | XOR-shared (bitwise) protocols: carries, the ring sign test and normalizer. See [`bitwise`](boolean.md#mpcbitwise) |
| `fp` | `MPCFP[TP]` | Fixed-point truncation and normalization. See [`fp`](fp.md) |
| `mhe` | `MPCMHE[TP]` | Multiparty homomorphic encryption (CKKS). See [`mhe`](mhe.md) |
| `debugger` | `MPCDebugger` | The switches and records of the `@debug` checks. See [Debugger](../debugger.md) |

## Methods

| Method | Description |
|---|---|
| `council(value)` | Collect one boolean vote from every compute party (CP0 gets an empty list). Returns `list[bool]`. Used to check and communicate certain properties between parties (e.g., if a variable is CKKS encrypted at each parties). |
| `done()` | Synchronize parties and close all connections |

The context managers (`allow_mpc_switch`, `default_modulus`, `default_encoding`, `delayed_truncation`, `detach_dealer`,
`stats_log`) are described under [Context managers](#context-managers).

## MHE setup

Unless the program is started with `--skip-mhe-setup`, `@main` calls `mpc.mhe.default_setup()`, which:

1. Generates per-party secret key shards
2. Runs collective public key generation (CKG)
3. Runs collective relinearization key generation (RKG)
4. Runs collective rotation key generation

Skip it for programs that use `Sharetensor` only.

## Context managers

Convenience context managers accessible via methods on `MPCEnv`:

### `mpc.allow_mpc_switch()`

Enables automatic [MPC and MHE switching](../../guides/switching.md) for the duration of the block. Inside this context, a `Ciphertensor @ ndarray` product may convert the ciphertensor to a Sharetensor (via the E2S protocol), multiply using Beaver-triple MPC, and convert back (via S2E) when a cost estimator determines this is cheaper than a pure-HE path. Every party runs the product, the trusted dealer included.

```python
with mpc.allow_mpc_switch():
    result = ct_a @ plain_b  # matmul may use MPC path if cheaper
```

See the dedicated [MPC and MHE switching](../../guides/switching.md) page for details.

### `mpc.default_modulus(modulus)`

Temporarily switch the default modulus (`mpc.default_mpc_modulus`, which `Sharetensor.enc` and the MP types' conversions
to MPC take when given none). Restores the original modulus on exit. Shares made under one modulus stay on it: an
operation on shares of two moduli raises.

```python
from sequre import MPC_FIELD_SIZE, MPC_RING_SIZE

with mpc.default_modulus(MPC_FIELD_SIZE):
    # new shares are field shares (the run's default is the ring, unless it was started with --use-field)
    ...
```

### `mpc.default_encoding(encoding)`

Temporarily switch the default ciphertensor encoding string. Restores the original encoding on exit.

```python
with mpc.default_encoding("diagonal"):
    ...
```

### `mpc.delayed_truncation()`

Suspends fixed-point truncation for the block: `mpc.fp.trunc` returns its input, and products keep scale $2^{2F}$.
Truncate the result once after the block. For a sum of single fixed-point products this saves an opening per product,
and it is valid while the untruncated sum stays below the truncation bound ($2^{K+F}$ by default). Protocols whose own
truncations cannot be deferred (division, square root, Decor's nonlinear functions, Chebyshev's recurrence) raise
`ValueError` inside the block, at every party before any round. Scopes nest; nothing is truncated on exit.

```python
with mpc.delayed_truncation():
    acc = a * b + c * d          # scale 2^(2F): no truncation yet
acc.itrunc(mpc)                  # one truncation for the whole sum (in place)
```

### `mpc.detach_dealer()`

Buffers the dealer's (CP0's) sends while the block runs and flushes them when the outermost block exits, so that a
benchmark can time the compute parties' work without the dealer's traffic. A measurement aid only: the dealer must not receive
inside the block (`MPCComms` raises if it does), and the buffer holds the whole block's traffic in memory. Blocks nest.

```python
with mpc.detach_dealer():
    y = sigmoid(mpc, x)          # CP0's masks are buffered, then sent at the end of the block
```

### `mpc.stats_log(msg, file_path, mode, file_only)`

Log operation statistics (multiplications, communication rounds, bytes sent, etc.) for a code block. Resets counters on entry and prints a summary on exit.

```python
with mpc.stats_log("Training phase"):
    model.fit(mpc, X=X, y=y, step=0.1, epochs=10, momentum=0.9)
```

Write stats to a file instead of (or in addition to) stdout:

```python
with mpc.stats_log("Inference", file_path="results/inference_stats.txt"):
    prediction = model.predict(mpc, X)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `msg` | `str` | `""` | Label printed alongside the stats summary |
| `file_path` | `str` | `""` | If non-empty, write stats to this file |
| `mode` | `str` | `"a+"` | File open mode |
| `file_only` | `bool` | `False` | If `True`, only write to file (suppress stdout) |
