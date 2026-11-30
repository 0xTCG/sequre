# Glossary

The terms these pages use, in one place.

Additive share
:   One of the random-looking numbers that add up to a secret. Each compute party holds one share of every value in
    a `Sharetensor`.

Beaver triple
:   Random values $a$, $b$ and $c = ab$, dealt as shares by the trusted dealer. One triple lets the parties multiply
    two shared values.

Bootstrap, refresh
:   The step that gives a ciphertext its levels back. In Shechi the compute parties do it together.

CKKS
:   The homomorphic encryption scheme Shechi uses. It computes on vectors of real numbers, approximately.

Ciphertext
:   An encrypted vector of numbers. One ciphertext holds thousands of them, in its *slots*.

Collective key
:   The encryption key the compute parties generate together. Each holds a share of the secret key, and decryption
    takes all of them.

Compute party (CP1, CP2, ...)
:   A party that holds data and takes part in the computation.

Decor
:   Sequre's method for evaluating nonlinear functions on shares without a polynomial approximation, in a constant
    number of rounds.

Distributed run
:   A run with each party on its own machine, connected by TLS.

Fixed point
:   The representation of real numbers on shares: an integer that stands for the number times $2^{32}$ (by default).

Hub
:   CP1, in its role as the party that adds up the others' contributions in a protocol.

Level
:   How many more multiplications a ciphertext can take before it must be refreshed.

Local run
:   A run with all parties on one machine, started with `--local`. For development.

MHE
:   Multiparty homomorphic encryption: homomorphic encryption under a collective key.

Modulus
:   The number that shares are computed modulo: the ring $2^{174}$ by default, or a prime field with `--use-field`.

MPA
:   *Multiparty aggregate.* A tensor whose value is the sum of one share per compute party. The additive mode of an
    `MPU`.

MPC
:   Secure multiparty computation. In these pages: computation on additive shares.

MPP
:   *Multiparty partition.* A tensor whose rows are split among the compute parties. The partition mode of an `MPU`.

MPU
:   *Multiparty union.* Shechi's main type: a tensor distributed over the parties, as an `MPP` or an `MPA`.

Party ID
:   The number of a party: 0 for the trusted dealer, 1 and up for the compute parties. `mpc.pid` in a program.

Reveal
:   To open a secure value. `reveal` opens it to the compute parties, and is how results leave a secure type.

Round
:   One exchange of messages among the parties. The usual measure of an MPC protocol's cost.

Scale
:   The factor by which CKKS multiplies numbers before it rounds them into a ciphertext.

Secure type
:   A type whose content no single party can read in full: `Sharetensor`, `MPU`, `MPP`, `MPA`, `Ciphertensor`.

Semi-honest
:   The assumption that every party follows the protocol but may try to learn from what it sees.

Sharetensor
:   A tensor of additive shares. Sequre's type for MPC.

Shechi
:   Sequre's MHE layer: the types `MPU`, `MPP`, `MPA` and `Ciphertensor`, and the switching between MHE and MPC.

Switch
:   The conversion of a value from ciphertexts to shares or back, in the middle of a computation.

Trusted dealer (CP0)
:   The party that deals the random values MPC protocols need. It holds no data and learns no result.

Truncation
:   The step after a fixed-point product that removes the extra fractional bits.
