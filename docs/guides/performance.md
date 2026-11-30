# Performance

A secure computation spends its time differently from the same computation in the clear: on rounds of messages
between the parties, and on arithmetic over large numbers or ciphertexts. This guide shows how to measure a program
and which choices matter most.

## Measure first

Wrap any block in `mpc.stats_log` to see what it cost:

```python
with mpc.stats_log("comparison"):
    g = greater(mpc, x, y)
```

When the block ends, each party prints its counters for it, one party after the other. This is CP1's report for
one comparison of two shared vectors:

```
comparison took 0.00024127960205078125s

comparison Statistics at CP1:
--------------------------
Secure multiplications: 0 at CP1.
...
Total bytes sent from CP1: 736.
Total send requests from CP1: 8.
Total receive requests from CP1: 25.
Total communication rounds at CP1: 8.
Beaver partitions: 6 at CP1.
Beaver reconstructs: 12 at CP1.
FP truncations: 0 at CP1.
```

The lines to watch are the **rounds** and the **bytes sent**. On one machine a round costs microseconds; across a
network it costs a round trip, and rounds usually decide the running time.

`mpc.stats_log(msg, file_path="stats.txt")` also writes the report to a file. The counters themselves are fields of
`mpc.stats`, such as `mpc.stats.rounds` and `mpc.stats.bytes_sent`; see the [statistics reference](../api/mpc/stats.md).

## Build in release mode

Debug builds, the default, are much slower. Time and deploy only `-release` builds:

```bash
sequre build -release my_protocol.codon -o my_protocol
```

## Work on whole tensors

A protocol takes the same number of rounds for a vector of a thousand values as for one value. A loop over the
elements pays those rounds a thousand times.

```python
total = (x * y).sum()                  # 3 rounds for the product, whatever the length

total = x[0] * y[0]                    # 3 rounds per iteration
for i in range(1, len(x)):
    total += x[i] * y[i]
```

[Tutorial 1](../tutorials/secure-functions.md#what-each-operation-costs) lists the rounds of each operation on
shares. Prefer sums to products, products to comparisons, and comparisons to divisions.

## Skip the key setup when nothing is encrypted

A program that uses `Sharetensor` only does not need Shechi's keys. `--skip-mhe-setup` saves their generation,
about ten seconds per run on one machine:

```bash
./my_protocol --local --skip-mhe-setup
```

## Pick the type that fits the work

- Many comparisons or divisions on modest data: `Sharetensor`.
- Large matrix products, or rows that live at different parties: `MPU`.

While every party holds its partition of an `MPU` in the clear, each computes on its own rows directly, at
plaintext speed for the steps that stay within a partition.
[Tutorial 3](../tutorials/distributed-data.md#shares-or-shechi) compares the two families.

## Stay on the ring

The default modulus, the ring, makes comparisons about 35 times faster than the prime field (`--use-field`), and
with them everything built on comparisons: clipping, maxima, ReLU-like activations, division. Products, exp, sin
and cos cost the same on both. Use the field only if you need its protocols.

## Truncate once

Every fixed-point product is followed by a truncation, which costs a round. For a sum of products you can truncate
once at the end:

```python
with mpc.delayed_truncation():
    acc = a * b + c * d          # products keep twice the fractional bits
acc.itrunc(mpc)                  # one truncation for the whole sum
```

This is valid while the sum stays in range, and protocols that must truncate inside, such as division and the
nonlinear functions, refuse to run in the block. See [`delayed_truncation`](../api/mpc/index.md#mpcdelayed_truncation).

## Time the compute parties alone

`mpc.detach_dealer()` holds back the dealer's messages while a block runs and sends them when it ends. Benchmarks
use it to time the compute parties' work without the dealer's traffic. It is a measurement aid only.

## Test under network delay

`NETWORK_DELAY_TIME` in `settings.codon` adds a delay, in microseconds, for every `NETWORK_DELAY_THRESHOLD` bytes
sent, so that a local run behaves more like a remote one. Both are compile-time constants; see
[Configuration](../deployment/configuration.md#compile-time-constants) for how to change them.
