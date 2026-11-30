# Security model

This page states who Sequre protects against, what it assumes, and what each party learns from a run.

## Semi-honest parties

Sequre assumes all parties follow the protocol correctly but may try to learn additional information from the messages they observe. This is the standard **semi-honest** model.

- **No malicious behavior**: Parties do not send forged messages, deviate from the protocol, or abort strategically.
- **Collusion**: Privacy holds against any single party, and against any coalition of compute parties that leaves at least one compute party out, as long as the trusted dealer (CP0) is not part of it. CP0 deals the correlated randomness (Beaver triples, masks), so CP0 together with any one compute party can recover values that were opened against that randomness. The MHE collective secret key is shared among the compute parties only (CP0 holds a zero share), so a collective decryption needs all of them.

## The trusted dealer

Party 0 (CP0) is a **trusted dealer**:

- It generates the correlated randomness the MPC protocols consume: Beaver triples, truncation and comparison
  masks, random bits.
- It holds no data. Its shares are zeros and its share of the collective secret key is the zero polynomial, so it
  takes no part in decryption and learns no input and no result.
- It stays connected for the whole run and makes the same calls as every other party, on placeholders.

The trust placed in it is narrow but real: CP0 knows the masks, so CP0 *together with* a compute party can recover
the values that were opened under them. Sequre does not replace the dealer with a cryptographic preprocessing
protocol; who runs CP0 is a decision of the deployment.

## Authenticated channels

In a distributed run, every pair of parties talks over its own mutual-TLS connection. Each party holds a certificate from the deployment's CA that names that party (`SEQURE_PARTY_CERT_NAME`, default `cp<pid>`), and both ends of a connection check that the other's certificate comes from the CA and names the party expected there. So no party, and no one else the CA certified, can take another party's place or sit in the middle of a connection and read or change what it carries: the pairwise and global PRG seeds, shares, masks and opened values. This rests on the CA issuing each party's name to that party only. A failed check stops the run; aborts are outside the semi-honest model.

A local run keeps all parties on one machine and connects them over UNIX sockets, without TLS.

## What each reveal discloses

A reveal discloses its result to the parties named below and nothing else, with the guarantees above (the smudging of decryption shares, the masks of the switches). CP0 learns none of these results: it gets placeholders.

| Operation | Who learns what |
|---|---|
| `Sharetensor.reveal` | Every compute party: the value |
| `MPCMHE.decrypt(x)`, `Ciphertensor.reveal(mpc)` (default) | Each compute party: the plaintexts of its own ciphertexts |
| `MPCMHE.decrypt(x, p)` | Every compute party: the plaintexts of compute party `p`'s ciphertexts |
| `MPCMHE.decrypt(x, -1)` | Every compute party: the plaintext of ciphertexts that are the same at all of them (an MPA aggregate) |
| `MPP.reveal()`, `MPU.reveal()` (partition mode) | Every compute party: the whole matrix (all partitions) |
| `MPP.reveal_local()` | Each compute party: its own partition, its semi-encrypted blocks included |
| `MPA.reveal()`, `MPU.reveal()` (additive mode) | Every compute party: the sum of the shares. Shares in the clear go out under pairwise masks that cancel in the sum: each sent vector is uniform to a party that lacks one of its masks, so any coalition learns only the sum of the other parties' shares. With two compute parties, the sum and one's own share give the other's share: that is inherent to revealing a sum |
| `MPA.reveal_local()`, `MPU.reveal_local()` (additive mode) | Each compute party: its own share (in the clear, or decrypted to it alone). An MPA that holds only its aggregate, the same ciphertexts at every party, reveals the sum to every compute party |

## Outside the model

- **Malicious parties.** A party that sends wrong messages or stops early is not defended against: it can spoil a
  result. The certificates keep outsiders out; they do not make an insider honest.
- **What the result gives away.** Sequre hides the inputs and the intermediate values. A revealed result can still
  say a lot about the inputs, as with a sum over two parties. Choosing what to reveal is up to the parties.
- **Public metadata.** The program, the shapes of all tensors and each party's number of rows are known to every
  party.
- **The machines themselves.** A compute party's own data is in the clear on its own machine.
