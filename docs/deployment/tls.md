# TLS certificates

Every connection between two parties of a distributed run is mutual TLS: both ends present a certificate, and each
checks the other's. This page explains what the certificates must contain, how to make test ones, and what to use
in production.

Sequre manages the keys of the secure computation itself. It does not create or renew TLS certificates; that is
your part.

## What a party checks

A party accepts the certificate at the other end of a connection only if:

- it is signed by the shared certificate authority (CA), and
- it **names the party expected there**: `cp0`, `cp1`, `cp2`, ... by default.

The name must appear as a subjectAltName DNS entry or, in a certificate that has no DNS entries, as the subject CN.
Wildcards are not accepted.

Because each end checks the other's name, a party cannot take another party's place, and nobody else the CA has
certified can sit in the middle of a connection. This rests on the CA giving each party's name to that party only.

A handshake that fails stops the run at both ends, with an error that names the expected party and the reason.
See [Troubleshooting](troubleshooting.md#a-peers-certificate-is-rejected).

## What each machine needs

A directory, `certs/` by default, with three files:

| File | Content |
|---|---|
| `ca.pem` | The CA's certificate. The same on every machine |
| `cp<pid>.pem` | This party's certificate |
| `cp<pid>-key.pem` | This party's private key. On this machine only |

## Test certificates

For development and tests, a script in the repository makes a CA and a certificate per party:

```bash
bash scripts/generate_certs.sh 3 certs      # number of parties, output directory
```

Each certificate names its party as a subjectAltName and as the CN. The private keys are readable by their owner
only. The CA's own key is deleted as soon as it has signed the certificates, so to add or replace a party you
generate a new set for all parties. Give each machine `ca.pem` and only its own certificate and key.

!!! warning "Not for production"
    The script is a development helper, not a certificate authority. Do not use its output to protect real data.

## Production certificates

Issue the parties' certificates from the PKI your organizations already trust: an enterprise CA, HashiCorp Vault, a
cloud or private CA. Each certificate must:

- be issued by a CA whose certificate is in `ca.pem`. A party presents only its own certificate, not a chain, so if
  an intermediate CA issues the certificates, `ca.pem` must hold the intermediate certificates as well as the root;
- carry the party's name, as above;
- be valid for both server and client authentication, since a party is the server of some connections and the
  client of others.

Keep the CA's private key off the machines that run Sequre, and renew the parties' certificates regularly.

If your CA issues DNS names, set the naming pattern to match, the same at every party:

```bash
export SEQURE_PARTY_CERT_NAME='party{pid}.example.org'
```

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SEQURE_CERT_DIR` | `certs` | Directory with the three files |
| `SEQURE_CA_CERT_FILE` | `ca.pem` | The CA certificate's file name |
| `SEQURE_PARTY_CERT_FILE` | `cp{pid}.pem` | The party certificate's file name |
| `SEQURE_PARTY_KEY_FILE` | `cp{pid}-key.pem` | The private key's file name |
| `SEQURE_PARTY_CERT_NAME` | `cp{pid}` | The name each party's certificate must carry. It must contain `{pid}`, be a DNS name (letters, digits, `-` and `.`), and be the same at every party |

`{pid}` is replaced by a party ID: the party's own in the file names, the peer's in the name a connection expects.

## Turning TLS off

`SEQURE_USE_TLS=0` makes the parties talk over plain TCP.

!!! danger
    Without TLS everything the parties exchange, shares, masks and seeds included, crosses the network unprotected
    and unauthenticated. Use it only to debug a connection problem, never with real data.

Local runs use UNIX sockets on one machine and never use TLS.
