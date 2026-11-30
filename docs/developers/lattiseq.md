# Lattiseq

Lattiseq is Sequre's from-scratch reimplementation of the [Lattigo](https://github.com/tuneinsight/lattigo) homomorphic encryption library — ported from Go into Codon. It provides the CKKS scheme, RLWE primitives, polynomial ring arithmetic, and distributed (multiparty) protocols that underpin every HE operation in Shechi.

## Why reimplement?

Lattigo is written in Go. Sequre's compiler and runtime are built on Codon (compiled Python). Calling Go from Codon via FFI would introduce:

- **Serialization overhead** — every ciphertext crossing the boundary must be marshalled
- **Loss of compiler visibility** — the Sequre IR passes cannot inspect or optimize Go code
- **Deployment friction** — users would need both Codon and Go toolchains

By reimplementing in Codon, Lattiseq gives the compiler full visibility into HE operations, and a Sequre program
stays a single native binary.

## Module structure

All files live under `stdlib/sequre/lattiseq/`:

| Module | Lattigo equivalent | Purpose |
|---|---|---|
| `ring.codon` | `ring/` | Polynomial ring $\mathbb{Z}_q[X]/(X^N+1)$ arithmetic, NTT, Montgomery reduction |
| `ringqp.codon` | `ringqp/` | Double-CRT ring $R_Q \times R_P$, uniform sampling |
| `rlwe.codon` | `rlwe/` | RLWE key types (`SecretKey`, `PublicKey`, `RelinearizationKey`, `RotationKeySet`), RLWE parameters |
| `ckks.codon` | `ckks/` | CKKS scheme: `Parameters`, `Ciphertext`, `Plaintext`, `Encoder`, `Encryptor`, `Decryptor`, `Evaluator` |
| `exact_encoder.codon` | `ckks/` (`EncoderBigComplex`) | Exact encoding on fixed-point integers, for values of any magnitude that fits |
| `drlwe.codon` | `drlwe/` | Distributed RLWE protocols: share types (`CKGShare`, `RKGShare`, `PCKSShare`, `RTGShare`) |
| `dckks.codon` | `dckks/` | Distributed CKKS: `RefreshProtocol`, E2S/S2E protocols, collective key-gen wrappers |
| `params.codon` | `ckks/params` | Pre-defined parameter sets (PN12 through PN16) |
| `utils.codon` | `utils/` | PRNG, sampling utilities |
| `stats.codon` | — | Precision measurement for CKKS outputs |

## Polynomial ring (`ring.codon`)

The core data structure is `Poly` — a polynomial in $\mathbb{Z}_q[X]/(X^N+1)$ stored in NTT (Number Theoretic Transform) form for $O(N \log N)$ multiplication.

Key operations:

- **NTT / InvNTT** — Forward and inverse number-theoretic transforms
- **Montgomery mul** — Coefficient-wise multiplication in Montgomery form
- **Add / Sub / Neg** — Modular coefficient arithmetic
- **Level-aware variants** — `_mm_*_lvl` methods operate only on the first `level+1` moduli in the RNS chain

The ring supports **RNS (Residue Number System)** representation: each coefficient is stored modulo multiple co-prime moduli $q_0, q_1, \ldots, q_L$, enabling word-sized arithmetic on big integers.

## RingQP (`ringqp.codon`)

Combines two rings $R_Q$ and $R_P$ for key-switching operations. The auxiliary modulus $P$ is used during relinearization to control noise growth:

$$\text{KeySwitch}(ct) \approx \frac{1}{P} \cdot \text{Decompose}(ct) \cdot \text{EvalKey}$$

Also provides `UniformSampler` for generating common reference polynomials (CRPs) from a shared PRNG seed.

## RLWE layer (`rlwe.codon`)

Defines the fundamental key types:

```
SecretKey      — Poly in R_QP (the secret)
PublicKey      — pair of Poly (RLWE encryption of zero)
RelinearizationKey — gadget ciphertexts for degree reduction
RotationKeySet — Galois keys for slot rotations
EvaluationKey  — bundles rlk + rotation keys for the Evaluator
```

RLWE `Parameters` stores ring degree (`logn`), modulus chains (`qi`, `pi`), Gaussian width (`sigma`), and Hamming weight (`h`).

## Parameter sets

`params.codon` defines the sets `PN12QP109` to `PN16QP1761` and three conjugate-invariant variants. Shechi's key setup
uses `DEFAULT_PARAMS`, which is `PN14QP438`. The [Lattiseq reference](../api/lattiseq.md#pre-defined-parameter-sets)
has the table.

## Next steps

- **[CKKS operations](ckks-operations.md)** — Encode, encrypt, evaluate, rotate.
- **[Shechi runtime](shechi-runtime.md)** — How distributed protocols use Lattiseq.
- **[Lattiseq API](../api/lattiseq.md)** — Complete reference.
