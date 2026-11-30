# Deployment model

A deployment is one program run by several organizations at once, each on its own machine with its own data. This
page describes the parts of such a run and gives the checklist for setting one up. The pages after it cover each
part in detail. For a hands-on first run, see [tutorial 5](../tutorials/running-across-machines.md).

## Who runs what

```mermaid
flowchart LR
    subgraph A["Organization A"]
        CP1["CP1<br/>compute party<br/>data of A"]
    end
    subgraph B["Organization B"]
        CP2["CP2<br/>compute party<br/>data of B"]
    end
    subgraph T["Trusted third party"]
        CP0["CP0<br/>trusted dealer<br/>no data"]
    end
    CP0 ---|"TLS, port 9001"| CP1
    CP0 ---|"TLS, port 9002"| CP2
    CP1 ---|"TLS, port 9003"| CP2
```

- **Each compute party** is run by an organization that holds data, on a machine it controls. Its data stays on that
  machine; what leaves it is shares, ciphertexts and the results the program reveals.
- **The trusted dealer** is run by someone all compute parties trust not to collude with any one of them. It holds
  no data and learns no result, but it must stay reachable for the whole run.
- **More organizations** means more compute parties: CP3, CP4 and so on. There is always exactly one dealer.

The [security model](../security/security-model.md) says what each party could learn and under which assumptions.

## What all parties must share

Some things must be identical at every party. A mismatch stops the run, in most cases at start and with a message
that names it.

| Must be the same | How |
|---|---|
| The program and the Sequre version | Build once, distribute the binary; or build from the same source with the same release |
| The list of parties, in order | `SEQURE_CP_IPS`, the dealer first |
| The program flags | `--use-field` and `--skip-mhe-setup` at every party or at none |
| The certificate authority | One `ca.pem` at every party |
| The settings of the secure types | Unchanged defaults, or the same [configuration](configuration.md) everywhere |

What the program reveals is part of this agreement too. Every `reveal` in the source is a disclosure all parties
accept by running it, so review the program together before the run.

## Checklist

1. **Install Sequre** on every machine, at the same path. [Installation](../getting-started/installation.md)
2. **Build the program** in release mode and copy the binary to every machine.
   [The `sequre` command](../getting-started/sequre-command.md#where-a-binary-runs)
3. **Issue a certificate** to every party from a CA they all trust. [TLS certificates](tls.md)
4. **Open the ports** between the machines. [Network and ports](network.md)
5. **Place each party's data** on its own machine. [Data in and out](data.md)
6. **Start every party** with its ID, all within about 100 seconds. The order does not matter; a party keeps trying
   to reach a peer for that long.
7. **Collect the results** at the compute parties. Each prints, or saves, what the program reveals to it.

## What happens in a run

```mermaid
sequenceDiagram
    participant CP0 as CP0, dealer
    participant CP1 as CP1
    participant CP2 as CP2
    Note over CP0,CP2: 1. TLS connections, each certificate checked by name
    Note over CP0,CP2: 2. Random seeds exchanged, settings compared
    Note over CP1,CP2: 3. Encryption keys generated together
    Note over CP0,CP2: 4. The program runs, every party in step
    Note over CP0,CP2: 5. Final synchronization, connections closed
```

1. Every party checks the address list and opens one TLS connection to each other party. Both ends present a
   certificate and check the other's name.
2. The parties exchange random seeds and compare their settings.
3. Unless the program was started with `--skip-mhe-setup`, the compute parties generate the encryption keys
   together.
4. The program runs. Every party executes the same operations in step.
5. The parties synchronize one last time, close their connections and print `Done`.

## When a party fails

A party that hits an error prints it and stops. Once the program itself is running, the party also names itself
(`CP1: FAILED (see its error report)`) and closes its connections, so that the others fail at their next message
from it instead of waiting. A party that is still listening for a peer that never arrives waits without limit: stop
it by hand.

There is no resuming: fix the cause and start the run again at every party.
[Troubleshooting](troubleshooting.md) covers the usual causes.

## Local and distributed runs compared

| | Local run (`--local`) | Distributed run (party ID) |
|---|---|---|
| Parties | Started for you on one machine | Started by each organization on its own machine |
| Connections | UNIX sockets, no TLS | TCP with mutual TLS |
| Data | Whatever the one machine holds | Each party's own |
| Use | Development, tests, benchmarks | Real data |

The program is the same in both.
