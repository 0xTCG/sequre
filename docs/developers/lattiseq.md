# Lattiseq

Lattiseq is Sequre's pure-Codon reimplementation of the [Lattigo](https://github.com/tuneinsight/lattigo) homomorphic encryption library, ported from Go into Codon. It provides the CKKS scheme, RLWE primitives, polynomial ring arithmetic, and distributed protocols underlying all HE operations in Shechi.

## Why reimplement in Codon?

Lattigo is written in Go, while Sequre's compiler and runtime are built on Codon. Calling Go from Codon over FFI would introduce:

- **Serialization overhead:** Every ciphertext crossing the FFI boundary would have to be marshalled.
- **Loss of compiler visibility:** Sequre IR passes could not inspect or optimize Go code.
- **Deployment friction:** Builds and users would need both Codon and Go toolchains.

Implementing Lattiseq in Codon gives the compiler full visibility into HE operations and keeps every Sequre program a single native binary.

## Module structure

All files live under `stdlib/sequre/lattiseq/`:

| Module | Lattigo equivalent | Purpose |
|---|---|---|
| `ring.codon` | `ring/` | Polynomial ring $\mathbb{Z}_q[X]/(X^N+1)$ arithmetic, NTT, Montgomery reduction |
| `ringqp.codon` | `ringqp/` | Double-CRT ring $R_Q \times R_P$, uniform sampling |
| `rlwe.codon` | `rlwe/` | RLWE key types (`SecretKey`, `PublicKey`, `RelinearizationKey`, `RotationKeySet`) |
| `ckks.codon` | `ckks/` | CKKS scheme (`Parameters`, `Ciphertext`, `Plaintext`, `Encoder`, `Encryptor`, `Decryptor`, `Evaluator`) |
| `exact_encoder.codon` | `ckks/` (`EncoderBigComplex`) | Exact fixed-point encoding independent of value magnitude |
| `drlwe.codon` | `drlwe/` | Distributed RLWE share types (`CKGShare`, `RKGShare`, `PCKSShare`, `RTGShare`) |
| `dckks.codon` | `dckks/` | Distributed CKKS protocols (`RefreshProtocol`, E2S/S2E, collective key gen) |
| `params.codon` | `ckks/params` | Pre-defined parameter sets (PN12 through PN16) |
| `utils.codon` | `utils/` | PRNG and sampling utilities |
| `stats.codon` | — | Precision measurement for CKKS outputs |

## Polynomial ring (`ring.codon`)

`Poly` represents a polynomial in $\mathbb{Z}_q[X]/(X^N+1)$ stored in NTT (Number Theoretic Transform) form for $O(N \log N)$ multiplication:

- **NTT / InvNTT:** Forward and inverse number-theoretic transforms.
- **Montgomery mul:** Coefficient-wise multiplication in Montgomery form.
- **Add / Sub / Neg:** Modular coefficient arithmetic.
- **Level-aware variants:** `_mm_*_lvl` methods operate only on the first `level + 1` moduli in the RNS chain.

Coefficients use **RNS (Residue Number System)** representation modulo co-prime moduli $q_0, q_1, \ldots, q_L$, allowing word-sized arithmetic on large moduli.

## RingQP (`ringqp.codon`)

Combines $R_Q$ and auxiliary ring $R_P$ for key-switching, where $P$ controls noise growth during relinearization:

$$\text{KeySwitch}(ct) \approx \frac{1}{P} \cdot \text{Decompose}(ct) \cdot \text{EvalKey}$$

Also provides `UniformSampler` to generate Common Reference Polynomials (CRPs) from a shared PRNG seed.

## RLWE layer (`rlwe.codon`)

Defines the core key types:

```
SecretKey          Poly in R_QP (the secret)
PublicKey          Pair of Poly (RLWE encryption of zero)
RelinearizationKey Gadget ciphertexts for degree reduction
RotationKeySet     Galois keys for slot rotations
EvaluationKey      Bundles relinearization + rotation keys for Evaluator
```

`Parameters` stores ring degree (`logn`), modulus chains (`qi`, `pi`), Gaussian width (`sigma`), and Hamming weight (`h`).

## Parameter sets

`params.codon` defines parameter sets `PN12QP109` through `PN16QP1761` plus three conjugate-invariant variants. Shechi defaults to `DEFAULT_PARAMS` (`PN14QP438`). See the [Lattiseq reference](../api/lattiseq.md#pre-defined-parameter-sets) for the full table.

## Next steps

- **[CKKS operations](ckks-operations.md):** Encode, encrypt, evaluate, and rotate.
- **[Shechi runtime](shechi-runtime.md):** How distributed protocols use Lattiseq.
- **[Lattiseq API](../api/lattiseq.md):** Complete reference.
