# Security model

This page states what Sequre assumes, who it protects against, and what each party learns from a run.

## Semi-honest parties

Sequre assumes **semi-honest** (honest-but-curious) parties: every party follows the protocol correctly, though it may try to infer information from the messages it receives.

- **No malicious deviations:** Parties do not forge messages, skip steps, or abort strategically.
- **Collusion tolerance:**
    - **Compute parties:** Privacy holds against any single compute party, and against any coalition that omits at least one compute party, provided CP0 is not in the coalition.
    - **MHE collective key:** The collective secret key is split among the compute parties only (CP0 holds a zero share), so collective decryption requires all compute parties.

## The trusted dealer

Party 0 (**CP0**) acts as the **trusted dealer**:

- **Role:** Generates correlated randomness consumed by MPC protocols (Beaver triples, truncation and comparison masks, random bits).
- **Zero data:** Holds zero-filled placeholder shares and a zero share of the collective secret key. It never participates in MHE decryption and learns no inputs or revealed outputs.
- **Synchronization:** Stays connected for the entire run and executes the same protocol calls on placeholders.

!!! note "Scope of trust in CP0"
    CP0 knows the masks it deals. If CP0 colludes with **any single compute party**, they can recover values opened under those masks. Sequre does not replace the dealer with cryptographic preprocessing; choosing who operates CP0 is a deployment decision.

## Authenticated channels

In a distributed run, every pair of parties communicates over a dedicated mutual-TLS connection:

- Each party holds a certificate signed by the deployment's shared CA naming that party (`SEQURE_PARTY_CERT_NAME`, default `cp<pid>`).
- Both ends verify that the peer's certificate is issued by the CA and names the expected party.
- Assuming the CA issues each party's name only to that party, no outsider or other CA-certified party can impersonate a peer or tamper with PRG seeds, shares, masks, or opened values.
- Certificate verification failures abort the run immediately (strategic aborts are outside the semi-honest model).

Local runs (`--local`) keep all parties on one machine over UNIX domain sockets without TLS.

## What each reveal discloses

Each reveal operation discloses its output only to the parties listed below (under the smudging and switching mask guarantees in [Parameters and guarantees](parameters.md#noise-and-masks-in-the-mhe-protocols)). CP0 receives placeholders and learns none of these results.

| Operation | Who learns what |
|---|---|
| `Sharetensor.reveal` | Every compute party: the plaintext value |
| `MPCMHE.decrypt(x)`, `Ciphertensor.reveal(mpc)` *(default)* | Each compute party: only the plaintexts of its own ciphertexts |
| `MPCMHE.decrypt(x, p)` | Every compute party: the plaintexts of compute party `p`'s ciphertexts |
| `MPCMHE.decrypt(x, -1)` | Every compute party: the plaintext of ciphertexts identical at all of them (e.g., an `MPA` aggregate) |
| `MPP.reveal()`, `MPU.reveal()` *(partition mode)* | Every compute party: the full matrix (all partitions) |
| `MPP.reveal_local()` | Each compute party: its own partition (including semi-encrypted blocks) |
| `MPA.reveal()`, `MPU.reveal()` *(additive mode)* | Every compute party: the sum of all shares |
| `MPA.reveal_local()`, `MPU.reveal_local()` *(additive mode)* | Each compute party: its own share (unless aggregate-only, which reveals the global sum to all) |

**How additive reveals protect individual shares:**

- When plaintext shares are revealed via `MPA.reveal()` / `MPU.reveal()`, each share is sent under pairwise masks that cancel in the sum. Any vector seen on the wire looks uniform to a party lacking one of its masks, so any coalition learns only the sum of the remaining parties' shares.
- With only **two** compute parties, knowing the sum and your own share inevitably reveals the other party's share.
- An `MPA` that holds *only* its encrypted aggregate (identical ciphertexts at every compute party) has no per-party share; calling `reveal_local()` on it reveals the global sum to every compute party.

## Outside the model

- **Malicious parties:** Sequre does not defend against parties that send malformed messages or drop out mid-run. TLS keeps outsiders out; it does not prevent insider misbehavior.
- **Output leakage:** Sequre hides inputs and intermediates, not inferences from the final output itself (such as a two-party sum). Parties should review and agree on every `reveal` in the program before running it.
- **Public metadata:** The program source, tensor shapes, and each party's row count are visible to all parties.
- **Local machines:** Each compute party's own input data resides in plaintext on its own machine.
