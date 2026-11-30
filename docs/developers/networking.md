# Networking

This page describes how the parties' connections are set up and what travels over them. To configure a run, see
[Network and ports](../deployment/network.md) and [TLS certificates](../deployment/tls.md).

## Channels

Every pair of parties shares one channel, set up by `MPCComms` in `stdlib/sequre/mpc/comms.codon` when the `mpc`
environment is created.

- **In a local run** a channel is a UNIX socket, a file `sock.<port>` in the working directory. The party that
  creates the file removes it once its peer has connected.
- **In a distributed run** a channel is a TCP connection. For parties $i < j$, party $i$ listens on all interfaces
  and party $j$ connects to party $i$'s address from `SEQURE_CP_IPS`.

Both use the same port numbering, `COMMUNICATION_PORT` plus an offset that is unique to the pair; see
[Ports](../deployment/network.md#ports).

A party sets up its channels in the order of the other parties' IDs. For each, it either listens and accepts
(lower ID) or connects (higher ID). A connection that is refused is retried once a second, up to 100 times
(`RETRY_CONNECT` in `stdlib/sequre/network/connect.codon`).

## TLS

On TCP channels each end creates a TLS context with its own certificate and the CA's, and names the party it expects
at the other end. The handshake fails unless the peer's certificate comes from the CA and carries that party's name.
With TLS on, a handshake runs on every TCP socket: one without a TLS context raises instead of carrying data in the
clear. UNIX sockets never use TLS.

## Seeds and settings

Once the channels are up, and before any protocol message:

1. **Seeds.** For every pair of parties, the one with the lower ID draws a random seed from the operating system and
   sends it to the other. Both seed the random stream they share with it. The dealer also broadcasts the seed of the
   global stream. See [Randomness](../api/mpc/randomness.md).
2. **Settings.** The parties exchange their settings once and each compares the others' with its own: the share
   width, the modulus, the fixed-point parameters, the number of parties, the `DEBUG` toggle and the mode of the
   `@debug` checks (`_settings` in `stdlib/sequre/mpc/env.codon`). A difference stops every party with a message
   that names both sides.

## The socket class

_Defined in `stdlib/sequre/network/socket.codon`_

The `CSocket` class abstracts both UNIX and INET sockets:

```python
# INET socket
sock = CSocket(ip_address="192.168.1.10", port="9000")

# UNIX socket
sock = CSocket(unix_file_address="/tmp/sequre_cp0_cp1.sock")
```

| Method | Description |
|---|---|
| `socket()` | Create the underlying OS socket |
| `bind()` | Bind to the configured address |
| `connect()` | Connect to the remote party |
| `open_channel()` | Bind, listen, accept, and TLS handshake (server side) |
| `init_ssl_ctx(pid, is_server, peer_pid=-1)` | Initialize the TLS context with party `pid`'s certificate and the CA. With `peer_pid`, the handshake also requires the peer's certificate to name party `peer_pid`; with -1, any certificate from the CA passes (the data-sharing socket) |
| `ssl_handshake_connect()` | Perform TLS handshake as client |
| `ssl_handshake_accept()` | Perform TLS handshake as server |

With TLS on, a handshake runs on every INET socket: one without a TLS context raises instead of carrying data in the clear.

## Messages

`mpc.comms` builds everything else on these channels: point-to-point sends and receives of serialized values,
reveals, secret sharing, and collective operations such as `collect` and `broadcast_from`. See the
[communication reference](../api/mpc/comms.md).

## The end of a run

`mpc.done()` prints the debugger's summary if there is one, synchronizes the parties, closes the sockets and prints
`Done`. `@main` calls it for you.

A party that fails names itself on standard error and closes its connections without the final synchronization,
so that the parties waiting on it fail at their next receive instead of waiting forever. In a local run, the
process that started the parties then waits five seconds for the others to stop and ends those still blocked.

## Verbose logging

Setting the compile-time constant `DEBUG` to `True` in `settings.codon` makes the runtime print the cost estimates
and kernel choices of matrix products and the progress of the key setup. It logs no network traffic, and it weakens
privacy; see [Configuration](../deployment/configuration.md#security-toggles).
