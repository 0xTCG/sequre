# Network and ports

In a distributed run every pair of parties holds one TCP connection, protected by [TLS](tls.md). This page tells
you which addresses and ports to configure.

## Addresses

List every party's IPv4 address in `SEQURE_CP_IPS`, separated by commas, in party order with the dealer first:

```bash
export SEQURE_CP_IPS=10.0.0.10,10.0.0.11,10.0.0.12
#                    CP0       CP1       CP2
```

- Set the **same list at every party**. Each party finds the others, and its own place, by position.
- Use **addresses, not host names**. Names are not resolved; every party checks every entry at start and stops on
  one that is not an IPv4 address.
- The **length of the list is the number of parties**.

## Ports

Each pair of parties has one connection. The party with the lower ID listens; the other connects to it.

With three parties:

| Connection | Listens | Port |
|---|---|---|
| CP0 and CP1 | CP0 | 9001 |
| CP0 and CP2 | CP0 | 9002 |
| CP1 and CP2 | CP1 | 9003 |

With four:

| Connection | Listens | Port |
|---|---|---|
| CP0 and CP1 | CP0 | 9001 |
| CP0 and CP2 | CP0 | 9002 |
| CP0 and CP3 | CP0 | 9003 |
| CP1 and CP2 | CP1 | 9004 |
| CP1 and CP3 | CP1 | 9005 |
| CP2 and CP3 | CP2 | 9006 |

In general, with $N$ parties the connection between CP$i$ and CP$j$, $i < j$, uses port

$$9000 + iN - \frac{i(i+1)}{2} + (j - i),$$

so the ports run from 9001 to $9000 + N(N-1)/2$.

**Firewall rule.** On each machine, allow inbound TCP on the ports where its party listens, from the machines of
the parties with higher IDs. The party with the highest ID listens on none.

The base, 9000, is the compile-time constant `COMMUNICATION_PORT`; see
[Configuration](configuration.md#compile-time-constants).

## Number of parties

A run needs at least three parties, the dealer and two compute parties, and can have at most 32. In a distributed
run the address list sets the number. In a local run it is three unless you set `SEQURE_CP_COUNT` (or `SEQURE_CP_IPS`
is set, whose length then counts):

```bash
SEQURE_CP_COUNT=4 ./my_protocol --local      # the dealer and three compute parties
```

## Starting order

Start the parties in any order. A party that cannot reach a peer yet prints `Retrying ...` and tries again every
second, 100 times. After that it stops with `CP<i> failed to connect to CP<j>`. The party that listens, the lower ID
of the pair, waits for the connection without a time limit.

## A trial on one machine

Give every party the loopback address to run a distributed setup on a single machine, TLS included:

```bash
export SEQURE_CP_IPS=127.0.0.1,127.0.0.1,127.0.0.1
```

[Tutorial 5](../tutorials/running-across-machines.md#dry-run-on-one-machine) does this step by step.

## Local runs

A local run (`--local`) uses none of the above. Its parties talk over UNIX socket files in the working directory,
without TLS. That is fine for development, because the traffic never leaves the machine, and it is the reason a
local run is not a deployment.
