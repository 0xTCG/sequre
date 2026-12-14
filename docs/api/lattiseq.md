# Lattiseq (CKKS)

_Defined in `stdlib/sequre/lattiseq/`_

Lattiseq is a pure-Codon reimplementation of the Go [Lattigo](https://github.com/tuneinsight/lattigo) library. It provides the CKKS approximate homomorphic encryption scheme used by Shechi.

## Module structure

| Module | Description |
|---|---|
| `ckks.codon` | CKKS scheme (`Parameters`, `Plaintext`, `Ciphertext`, `Evaluator`, `Encoder`, `Encryptor`, `Decryptor`) |
| `exact_encoder.codon` | `ExactEncoder`: magnitude-independent fixed-point CKKS encoding |
| `rlwe.codon` | Ring-LWE key primitives (`SecretKey`, `PublicKey`, `RelinearizationKey`, `RotationKeySet`) |
| `ring.codon` | Polynomial ring arithmetic (`Ring`, `Poly`, NTT, modular reduction) |
| `ringqp.codon` | QP-basis ring (`Ring`, `Poly`, `UniformSampler`) |
| `params.codon` | Pre-defined CKKS parameter sets |
| `dckks.codon` | Distributed CKKS protocols (PCKS, CKG, RKG, Refresh, E2S, S2E) |
| `bootstrapping.codon` | Single-key CKKS `Bootstrapper` (Lattigo circuit; Shechi uses `dckks.codon` collective refresh instead) |
| `drlwe.codon` | Distributed RLWE share types (`PCKSShare`, `CKGShare`, `RKGShare`, `RTGShare`) |
| `utils.codon` | Modular arithmetic utilities and PRNG |
| `stats.codon` | Precision analysis for CKKS plaintexts |

*(In `bootstrapping.codon`, a level-0 input may use any scale up to $Q_0 / \text{message ratio}$ rounded to an exact power of two; the circuit scales the mod-up multiple of $Q_0$ by $T = SF / 2^{\mathrm{round}(\log_2 Q_0)}$, and the output scale records the input's ratio to that bound.)*

## Pre-defined parameter sets

| Name | $\log N$ | Slots | $Q$ moduli | $P$ moduli | Security |
|---|---|---|---|---|---|
| `PN12QP109` | 12 | 2,048 | 2 | 1 | 128-bit |
| `PN13QP218` | 13 | 4,096 | 6 | 1 | 128-bit |
| `PN14QP438` | 14 | 8,192 | 10 | 2 | 128-bit |
| `PN15QP880` | 15 | 16,384 | 18 | 3 | 128-bit |
| `PN16QP1761` | 16 | 32,768 | 34 | 4 | 128-bit |

- `PN14QP438` is the default (`DEFAULT_PARAMS`). The highest ciphertext level is `(Q moduli count) - 1`.
- `PN12QP109CI`, `PN13QP218CI`, and `PN14QP438CI` are conjugate-invariant variants with twice as many slots for real-only arithmetic.
- **CRT reconstruction limit:** Big-integer CRT decoding (used by E2S and collective refresh) requires the level modulus to fit in 512 bits: all levels of `PN14QP438`, up to level 11 of `PN15QP880`, and up to level 9 of `PN16QP1761` (higher levels raise `ValueError`).

## Key types

### `Parameters`

Holds the CKKS configuration: ring degree, modulus chain, default scale, and slot count.

```python
from sequre.lattiseq.ckks import new_parameters_from_literal
from sequre.lattiseq.params import DEFAULT_PARAMS

params = new_parameters_from_literal(DEFAULT_PARAMS)
slots = params.slots()         # 8192 with DEFAULT_PARAMS
max_level = params.max_level() # 9
```

### `Plaintext` and `Ciphertext`

CKKS plaintext and ciphertext polynomial containers.

### `Evaluator`

Performs homomorphic operations on ciphertexts:

| Operation | Method |
|---|---|
| Add | `evaluator.add(ct1, ct2)` (aligns mismatched scales automatically; see [CKKS addition](../developers/ckks-operations.md#addition)) |
| Multiply | `evaluator.mul(ct1, ct2)` |
| Relinearize | `evaluator.relinearize(ct)` |
| Rescale | `evaluator.rescale(ct)` |
| Rotate | `evaluator.rotate(ct, k)` |

### `EncoderComplex128`

Encodes and decodes `complex` vectors in double precision. Its encoding error scales with value magnitude ($\approx \lvert v \rvert \cdot 2^{-52}$ per slot).

### `ExactEncoder`

_Defined in `exact_encoder.codon`._ Encodes and decodes fixed-point values so error depends only on CKKS coefficient rounding ($\le N / (2\Delta)$ per slot), not value magnitude. Used by protocols that mask secrets under large random polynomials; see [Exact encoding](../developers/ckks-operations.md#exact-encoding).

| Method | Description |
|---|---|
| `new_exact_encoder(params)` | Create an exact encoder (standard ring only) |
| `encode_fixed_point(real, imag, frac_bits, plaintext, log_slots)` | Encode $(\text{real} + i \cdot \text{imag}) / 2^{\text{frac\_bits}}$ (`lattiseq_exact_int` lists) at `plaintext`'s level and scale |
| `decode_fixed_point(plaintext, log_slots, frac_bits)` | Decode and round slots multiplied by $2^{\text{frac\_bits}}$ |
| `encode_coeffs(real, imag, frac_bits, scale, log_slots)` | Encode directly to integer coefficient vectors |
| `decode_coeffs(coeffs, scale, log_slots, frac_bits)` | Decode integer coefficient vectors directly |
| `coeffs_to_poly(coeffs, log_slots, poly)` | Convert integer coefficients to RNS polynomial form |
| `poly_to_coeffs(poly, log_slots)` | Reconstruct integer coefficients from RNS polynomial form |
| `encode(values, plaintext, log_slots)` / `decode(plaintext, log_slots)` | Float-compatible interface matching `EncoderComplex128` |

Values exceeding `LATTISEQ_EXACT_INT_SIZE` minus ~25 working bits raise `ValueError` instead of silently losing precision.

### `PkEncryptor` and `Decryptor`

Public-key encryption and secret-key decryption.

## Distributed protocols (dCKKS)

Coordinate key generation and ciphertext maintenance across compute parties:

| Protocol | Purpose |
|---|---|
| `CKG` (Collective Key Gen) | Generate a shared public key from per-party secret key shards |
| `RKG` (Relin Key Gen) | Generate shared relinearization keys |
| `RotKG` (Rotation Key Gen) | Generate shared rotation (Galois) keys |
| `PCKS` (Public Collective Key Switch) | Re-encrypt under another collective key |
| `Refresh` | Restore ciphertext noise budget via collective bootstrapping |
| `E2S` / `S2E` | Convert between encrypted and secret-shared representations |
