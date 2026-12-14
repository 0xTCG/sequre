# The `mpc` environment

_Defined in `stdlib/sequre/mpc/env.codon`_

`MPCEnv[TP]` is a party's runtime environment: its identity, network connections, random streams, and protocol modules. Every secure function receives it as its first argument, `mpc`.

## Getting one

You do not construct an `MPCEnv` directly. The [`@main`](../decorators.md#main) decorator creates it, connects the parties, and passes it to your entry function:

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
| `pid` | `int` | This party's ID (`0` = trusted dealer, `1..N` = compute parties) |
| `local` | `bool` | Whether running in local (forked) mode |
| `default_mpc_modulus` | `TP` | Default MPC modulus: the ring $2^L$, or the field $2^L - c$ with `--use-field` |
| `default_ciphertensor_encoding` | `str` | Default encoding for `Ciphertensor` |
| `default_allow_mpc_switch` | `bool` | Whether automatic MPC ↔ MHE switching is enabled |
| `default_allow_diagonal_results` | `bool` | Whether matrix products may pick a diagonal-output kernel (`True` by default; see [Matrix products](../../developers/ciphertensor-internals.md#matrix-products)) |
| `stats` | `MPCStats` | Operation and byte-transfer counters ([`stats`](stats.md)) |
| `randomness` | `MPCRandomness` | PRG streams and seed management ([`randomness`](randomness.md)) |
| `comms` | `MPCComms[TP]` | Network I/O, sharing, and reveals ([`comms`](comms.md)) |
| `arithmetic` | `MPCArithmetic[TP]` | Beaver-triple multiplication and partitioning ([`arithmetic`](arithmetic.md)) |
| `polynomial` | `MPCPolynomial[TP]` | Lagrange interpolation and polynomial evaluation ([`polynomial`](arithmetic.md#mpcpolynomial)) |
| `boolean` | `MPCBoolean[TP]` | Bit decomposition and Boolean circuits ([`boolean`](boolean.md)) |
| `bitwise` | `MPCBitwise[TP]` | XOR-shared protocols: carries, ring sign test, normalizer ([`bitwise`](boolean.md#mpcbitwise)) |
| `fp` | `MPCFP[TP]` | Fixed-point truncation and normalization ([`fp`](fp.md)) |
| `mhe` | `MPCMHE[TP]` | Multiparty homomorphic encryption in CKKS ([`mhe`](mhe.md)) |
| `debugger` | `MPCDebugger` | Switches and records for `@debug` checks ([Debugger](../debugger.md)) |

## Methods

| Method | Description |
|---|---|
| `council(value)` | Collect one boolean vote from every compute party (returns `list[bool]`; CP0 receives an empty list). Used to agree on party state (e.g., whether tensors are CKKS-encrypted at each party). |
| `done()` | Synchronize all parties and close connections |

See [Context managers](#context-managers) for `allow_mpc_switch`, `default_modulus`, `default_encoding`, `delayed_truncation`, `detach_dealer`, and `stats_log`.

## MHE setup

Unless started with `--skip-mhe-setup`, `@main` runs `mpc.mhe.default_setup()`, which:

1. Generates per-party secret key shards.
2. Runs collective public key generation (CKG).
3. Runs collective relinearization key generation (RKG).
4. Runs collective rotation key generation (RTG).

Pass `--skip-mhe-setup` for programs that only use `Sharetensor`.

## Context managers

### `mpc.allow_mpc_switch()`

Enables automatic [MPC and MHE switching](../../guides/switching.md) inside the `with` block. When enabled, `Ciphertensor @ ndarray` may convert to `Sharetensor` (via E2S), multiply in MPC, and convert back (via S2E) whenever the cost estimator finds it cheaper than pure HE. Call the product at every party, including CP0.

```python
with mpc.allow_mpc_switch():
    result = ct_a @ plain_b  # matmul uses MPC path if cheaper
```

### `mpc.default_modulus(modulus)`

Temporarily changes `mpc.default_mpc_modulus` (used by `Sharetensor.enc` and multiparty conversions to MPC) and restores it on exit. Shares keep the modulus they were created with; operating on shares with mismatched moduli raises `ValueError`.

```python
from sequre import MPC_FIELD_SIZE, MPC_RING_SIZE

with mpc.default_modulus(MPC_FIELD_SIZE):
    # New shares use the prime field instead of the default ring
    ...
```

### `mpc.default_encoding(encoding)`

Temporarily changes the default `Ciphertensor` encoding string and restores it on exit.

```python
with mpc.default_encoding("diagonal"):
    ...
```

### `mpc.delayed_truncation()`

Suspends fixed-point truncation inside the block: `mpc.fp.trunc` becomes a no-op and products stay at scale $2^{2F}$. Truncate once afterward with `.itrunc(mpc)`.

- **When to use:** Sums of single fixed-point products, saving one communication round per product while the sum stays below the truncation bound ($2^{K+F}$ by default).
- **Restrictions:** Protocols whose internal truncations cannot be deferred (division, square root, Decor nonlinear functions, Chebyshev recurrence) raise `ValueError` at every party before any communication.
- **Nesting:** Scopes nest; exiting does not trigger truncation automatically.

```python
with mpc.delayed_truncation():
    acc = a * b + c * d          # scale 2^(2F): no truncation yet
acc.itrunc(mpc)                  # one truncation for the whole sum (in place)
```

### `mpc.detach_dealer()`

Buffers the trusted dealer's (CP0's) outgoing messages during the block and flushes them when the outermost block exits.

- **Use case:** Benchmarking compute-party execution without dealer traffic overhead.
- **Restrictions:** Measurement aid only. CP0 must not receive messages inside the block (`MPCComms` raises if it does), and all buffered traffic stays in memory until exit. Blocks nest.

```python
with mpc.detach_dealer():
    y = sigmoid(mpc, x)          # CP0's masks are buffered until block exit
```

### `mpc.stats_log(msg, file_path, mode, file_only)`

Logs operation statistics (multiplications, communication rounds, bytes sent, etc.) for a code block, resetting counters on entry and printing a summary on exit.

```python
with mpc.stats_log("Training phase"):
    model.fit(mpc, X=X, y=y, step=0.1, epochs=10, momentum=0.9)

# Write to a file instead of (or alongside) stdout
with mpc.stats_log("Inference", file_path="results/inference_stats.txt"):
    prediction = model.predict(mpc, X)
```

| Parameter | Type | Default | Description |
|---|---|---|---|
| `msg` | `str` | `""` | Label printed with the summary |
| `file_path` | `str` | `""` | Output file path (if non-empty) |
| `mode` | `str` | `"a+"` | File open mode |
| `file_only` | `bool` | `False` | If `True`, write only to `file_path` (suppress stdout) |
