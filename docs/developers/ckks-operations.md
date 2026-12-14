# CKKS Operations

This page covers the CKKS (Cheon–Kim–Kim–Song) scheme implemented in `stdlib/sequre/lattiseq/ckks.codon` for approximate homomorphic arithmetic on complex or real vectors.

## CKKS overview

CKKS encodes a vector of up to $N/2$ complex numbers into a polynomial in $R_Q = \mathbb{Z}_Q[X]/(X^N+1)$, then encrypts it under RLWE:

$$\text{ct} = (c_0, c_1) = (a \cdot s + m + e, \;-a)$$

where $s$ is the secret key, $a$ is uniform random, $m$ is the encoded message, and $e$ is Gaussian noise. Decryption computes $c_0 + c_1 \cdot s = m + e$, recovering the message plus a small noise term.

## Encode and decode

`EncoderComplex128` maps between `list[complex]` and `Plaintext`:

- **Encoding (`encoder.encode(values, plaintext, log_slots)`):** Applies the inverse canonical embedding (IDFT on roots of unity), scales by $\Delta$ (`default_scale`), and rounds to polynomial coefficients.
- **Decoding (`encoder.decode(plaintext, log_slots)`):** Reads polynomial coefficients, divides by the current scale, and applies the canonical embedding (DFT).

Because `EncoderComplex128` works in double precision (`complex`, two 64-bit floats), its error grows with input magnitude, at roughly $\lvert v \rvert \cdot 2^{-52}$ per slot.

### Exact encoding

`ExactEncoder` (`exact_encoder.codon`) eliminates magnitude-dependent error. Protocols that mask secrets under huge random polynomials (e.g., $2^{150}$) require it, because double-precision encoding would introduce $\sim 2^{98}$ error.

Slots represent fixed-point integers $z = Z / 2^f$, where the real and imaginary parts of $Z$ are `lattiseq_exact_int` (`Int[LATTISEQ_EXACT_INT_SIZE]`):

- **Encoding:** Computes $\text{round}(\Delta \cdot \text{IFFT}(z))$ via fixed-point integer FFT (double-width products, precomputed multi-precision roots of unity), accurate within $2^{-16}$ before rounding regardless of magnitude.
- **Decoding:** Reconstructs centered coefficients exactly via CRT and computes $\text{round}(2^f \cdot \text{FFT}(c) / \Delta)$ the same way.
- **Precision:** Only CKKS coefficient rounding remains: at most $N / (2\Delta)$ per slot ($\approx 6 \times 10^{-9}$ for $N = 2^{14}, \Delta = 2^{34}$ at any magnitude).

```python
from sequre.lattiseq.exact_encoder import new_exact_encoder

exact = new_exact_encoder(params)
exact.encode_fixed_point(real, imag, frac_bits, plaintext, log_slots)  # lists of lattiseq_exact_int
real, imag = exact.decode_fixed_point(plaintext, log_slots, frac_bits)
```

`encode_coeffs` / `decode_coeffs` operate directly on integer coefficient vectors, and `coeffs_to_poly` / `poly_to_coeffs` convert between integer coefficients and RNS polynomial form.

**Limits and performance:**

- **Integer width:** `LATTISEQ_EXACT_INT_SIZE` is 256 bits (512 bits with 256-bit MPC integers), reserving ~25 bits of working room. Encoding needs $\log_2(\max\lvert z \rvert \cdot \Delta) + 25$ bits; decoding needs $\log_2\max\lvert c \rvert + \log_2(\text{slots}) + f - \log_2\Delta + 25$ bits. Overflow raises `ValueError`.
- **Wrapping modulo $Q$:** Coefficients reduce modulo the plaintext moduli without a range check, so homomorphic sums of large masked encodings still decode to the true sum whenever the sum itself is small.
- **Ring:** Standard ring only (not conjugate-invariant).
- **Speed (4 threads, $2^{13}$ slots, top level of `PN14QP438`):** 5.5 ms encode / 4.8 ms decode (vs. 1.3 ms / 10 ms for `EncoderComplex128`).

## Encrypt and decrypt

- **Public-key encryption (`encryptor.encrypt_new(plaintext)`):** Samples a fresh RLWE encryption of zero using `pk` and adds the plaintext.
- **Secret-key decryption (`decryptor.decrypt_new(ciphertext)`):** Computes $c_0 + c_1 \cdot s$ to recover the noisy plaintext. In multiparty mode, each compute party produces a partial decryption with `sk_shard` and the hub sums them.

## Evaluator operations

### Addition

```python
evaluator.add(ct_a, ct_b, ct_out)
```

Adds two ciphertexts coefficient-wise with additive noise growth, which is free when both operands share the same scale (within $10^{-9}$ relative).

Because rescaling divides by a prime *close* to $\Delta$, a rescaled product's scale differs slightly ($\sim 10^{-5}$) from a fresh ciphertext's scale. Adding them directly would bias every slot systematically, so the evaluator aligns scales first:

1. **Level-0 pending rescale:** If an operand at level `0` has an unrescaled product scale (ratio $\ge 2^{20}$), it is rescaled first using its own levels (otherwise its scale would overflow the modulus) and aligned if a spare level remains. Above level `0`, step 2 matches scales exactly and preserves the product scale for its own rescale (matching Lattigo: rescaling inside `add` would lower levels prematurely in recurrences like Clenshaw, though the multiparty layer explicitly rescales products added to ciphertexts at `bootstrap_min_level` so sums stay refreshable).
2. **Integer scale ratio:** Multiplies the smaller-scale operand by the integer ratio, which is exact and costs no levels (splitting ratios above $2^{62}$ into two integer factors).
3. **Spare-level scale adjustment:** For any non-integer ratio where one operand has a level to spare, scales that operand by $\text{round}(q \cdot s_{\text{target}} / s)$ and rescales once (accurate to $\sim 2^{-30}$). Only that operand spends a level. *(Because this rescale has a cost, `Ciphertensor` encodes public addends directly at each ciphertext's level and scale to avoid it.)*
4. **Fallback (same level or unaligned ratio):** Matches Lattigo without spending a level: ratios $\ge 2$ multiply the smaller operand by the nearest integer, while smaller ratios are treated as equal (leaving a $\sim 10^{-6}\text{–}10^{-4}$ residual rather than burning a level near the bootstrap floor or level 0).

*(By comparison, Lattigo treats all ratios $< 2$ as equal and scales by $\lfloor\text{ratio}\rfloor$ above 2 regardless of levels.)*

### Scalar operations

```python
evaluator.add_const(ct, constant, ct_out)   # ct + Δ·constant
evaluator.mul_const(ct, constant, ct_out)   # ct × constant
```

- `add_const` encodes `constant` at `ct`'s scale and adds it. When `ct_out` is a separate ciphertext, `ct` is copied into `ct_out` first so `ct` stays unchanged (`add_const_new` and `sub_const_new` allocate a fresh ciphertext).
- `mul_const` multiplies coefficients directly, doubling the scale.

### Multiplication

```python
evaluator.mul_relin(ct_a, ct_b, do_relin, ct_out)
```

1. **Tensor product:** $(c_0^A, c_1^A) \otimes (c_0^B, c_1^B)$ produces a degree-2 ciphertext $(d_0, d_1, d_2)$.
2. **Relinearization (`do_relin=True`):** Applies `RelinearizationKey` to reduce back to degree 1.
3. **Scale:** Output scale becomes $\Delta^2$ and must be rescaled afterward.

### Rescale

```python
evaluator.rescale(ct, target_scale, ct_out)
```

Divides the ciphertext modulus by the top prime $q_L$, reducing scale from $\Delta^2$ back to $\approx \Delta$ and **consuming one level**. After $L$ rescales, the ciphertext must be bootstrapped.

### Rotation

```python
evaluator.rotate(ct, k, ct_out)
```

Applies Galois automorphism $\sigma_{5^k}$ using keys from `RotationKeySet` to cyclically shift plaintext slots by $k$.

### Reduce-add

```python
evaluator.reduce_add(ct, size)
```

Sums the first `size` slots into slot `0` in a $\log$-depth tree of rotations and additions.

## Level and scale tracking

| Property | Meaning |
|---|---|
| `level()` | Remaining RNS moduli (decreases by 1 per rescale) |
| `scale` | Current encoding scale (squares on multiply, divides by $q_L$ on rescale) |

`MPCMHE` triggers collective bootstrapping automatically in `refresh()` whenever `level() <= bootstrap_min_level`.

## Distributed protocols (`dckks.codon`)

| Protocol | Constructor | Purpose |
|---|---|---|
| `CKGProtocol` | `new_ckg_protocol` | Collective public key generation |
| `RKGProtocol` | `new_rkg_protocol` | Collective relinearization key generation |
| `RTGProtocol` | `new_rot_kg_protocol` | Collective rotation key generation |
| `PCKSProtocol` | `new_pcks_protocol` | Public collective key switching |
| `RefreshProtocol` | `new_refresh_protocol` | Collective bootstrapping |
| `E2SProtocol` | `new_e2s_protocol` | Encryption-to-Shares (HE → MPC) |
| `S2EProtocol` | `new_s2e_protocol` | Shares-to-Encryption (MPC → HE) |

Each protocol follows three steps:

1. Each party computes a **share** from `sk_shard` and a shared CRP (generated deterministically from a shared PRG seed, never transmitted).
2. Parties send shares to the **hub** party.
3. The hub **aggregates** the shares into the final result.

## Next steps

- **[Lattiseq](lattiseq.md)** — Module structure and ring arithmetic.
- **[Shechi runtime](shechi-runtime.md)** — How `MPCMHE` orchestrates these protocols.
- **[Protocols](../security/protocols.md)** — Mathematical foundations.
