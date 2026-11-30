# 5. Running across machines

In a distributed run each party is a process on its own machine. The program does not change: you give each party
its ID, the addresses of all parties and a certificate. This tutorial sets that up twice, first with three terminals
on one machine, then across three machines.

## What a distributed run needs

| | What | Where |
|---|---|---|
| 1 | Sequre, installed at the same path | Every machine |
| 2 | The program, built once | Copied to every machine |
| 3 | A certificate and key for the party, and the CA's certificate | Every machine, in `certs/` |
| 4 | The list of all parties' addresses, in party order | The same at every party |
| 5 | Open ports between the machines | 9001 to 9003 for three parties |
| 6 | The party's own data | Only on that party's machine |

## Dry run on one machine

A dry run with three terminals checks everything but the network between machines.

**Build the program.** Use `first.codon` from [your first program](../getting-started/first-program.md):

```bash
sequre build -release first.codon -o first
```

Building needs `g++` on the build machine; see [Installation](../getting-started/installation.md#what-you-need).

**Make test certificates.** From a clone of the repository:

```bash
bash scripts/generate_certs.sh 3 certs
```

This writes `certs/ca.pem` and, for each party, `certs/cp<pid>.pem` and `certs/cp<pid>-key.pem`. These are for
testing; [TLS certificates](../deployment/tls.md) covers real ones.

**Start the parties**, each in its own terminal, in the directory that holds `first` and `certs/`:

```bash
export SEQURE_CP_IPS=127.0.0.1,127.0.0.1,127.0.0.1

./first 0 --skip-mhe-setup     # terminal 1: CP0, the trusted dealer
./first 1 --skip-mhe-setup     # terminal 2: CP1
./first 2 --skip-mhe-setup     # terminal 3: CP2
```

The number is the party ID. CP1's terminal shows:

```
127.0.0.1:9001: TLS handshake complete (client): CP0 verified as "cp0".
127.0.0.1:9001: Connected.
0.0.0.0:9003:   Channel open: awaiting connection ...
0.0.0.0:9003:   TLS handshake complete (server): CP2 verified as "cp2".
CP1:    MPC initialized on the ring 2^174
CP1:    average salary: 59.1875
CP1:    salaries above 60: 2.0
CP1:    Done
```

You have now seen each pair of parties connect, check each other's certificate by name, and compute the same
result as the local run.

The order in which you start the parties does not matter. A party whose peer is not listening yet prints
`Retrying ...` once a second and gives up after about 100 seconds. A party that listens waits for its peer as long
as it takes.

## Across three machines

Four things change.

**Addresses.** List the machines' IPv4 addresses, the dealer's first. Host names are not resolved. Set the same
line on every machine:

```bash
export SEQURE_CP_IPS=10.0.0.10,10.0.0.11,10.0.0.12
```

**Ports.** Every pair of parties has one connection, and the party with the lower ID listens for it:

| Connection | Listens | Port |
|---|---|---|
| CP0 and CP1 | CP0 | 9001 |
| CP0 and CP2 | CP0 | 9002 |
| CP1 and CP2 | CP1 | 9003 |

So CP0's machine must accept connections on ports 9001 and 9002, and CP1's on 9003.
[Network and ports](../deployment/network.md) has the rule for more parties.

**Certificates.** Give each machine a `certs/` directory with `ca.pem` and only its own certificate and key. No
machine needs another party's key.

**The binary.** Copy `first` to each machine. It runs wherever Sequre is installed at the same path as on the
machine that built it.

Then start each party on its machine:

```bash
./first 0 --skip-mhe-setup     # on 10.0.0.10
./first 1 --skip-mhe-setup     # on 10.0.0.11
./first 2 --skip-mhe-setup     # on 10.0.0.12
```

## With each party's own data

The program from [tutorial 4](loading-private-data.md) reads a file at every compute party. Build it once:

```bash
sequre build -release examples/collective_load.codon -o collective_load
```

On each machine, put the binary in a directory that has `certs/` and `examples/data/`, and start it with the
party's ID. This program uses Shechi, so it runs the key setup:

```bash
./collective_load 1     # likewise 0 and 2 on their machines
```

The example writes its own stand-in files into `examples/data/` before it loads them. After the run, CP1's
directory holds only the `cp1` files and CP2's only the `cp2` files: each party's rows were read on its own
machine and never left it in the clear. In your own program the path is yours to choose, and every party can use
the same one.

## When it does not connect

| You see | Likely cause |
|---|---|
| `Retrying ...`, then `CP<i> failed to connect to CP<j>` | The peer is not running, the addresses are in a different order at the two parties, or a firewall blocks the port |
| `... is not an IPv4 address` | `SEQURE_CP_IPS` holds a host name |
| `certificate was rejected: hostname mismatch` | A party presented another party's certificate |
| `the parties' MPC settings differ` | The parties were started with different flags, or built with different Sequre versions |

[Troubleshooting](../deployment/troubleshooting.md) explains each of these in full.

## Next

You have walked the whole path: a secure function, three kinds of data, private files, and separate machines.
From here:

- [Deployment](../deployment/model.md) for what a production run needs: certificates from a real CA, firewalls,
  configuration.
- [Guides](../guides/secure-types.md) for single topics.
- [Security model](../security/security-model.md) for what the parties can and cannot learn.
