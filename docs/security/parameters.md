# Parameters and guarantees

This page gives the numbers behind the [security model](security-model.md): the hardness assumption, the sizes
of moduli and masks, what each protocol hides and how exactly it computes.

## Hardness assumption

### Ring Learning with Errors (RLWE)

The CKKS scheme (and all HE in Shechi) is based on the hardness of the **RLWE problem** over the cyclotomic ring $R = \mathbb{Z}[X]/(X^N+1)$:

!!! abstract "RLWE assumption"
    Given polynomials $(a_i, b_i = a_i \cdot s + e_i) \in R_q^2$ where $s \leftarrow \chi_s$ and $e_i \leftarrow \chi_e$ are sampled from secret and error distributions, it is computationally infeasible to distinguish $(a_i, b_i)$ from uniform random pairs in $R_q^2$.

Parameters:

- $N$ (ring degree) — controls security level and slot count. Sequre uses $N \in \{4096, 8192, 16384, 32768, 65536\}$
- $q$ (ciphertext modulus) — product of RNS primes. Larger $q$ allows more levels but weakens security for fixed $N$
- $\sigma$ (Gaussian width) — standard deviation of the error distribution, typically 3.2

Security is estimated using the [Lattice Estimator](https://github.com/malb/lattice-estimator). Sequre's default parameters target **128-bit security**.

### Decisional composite residuosity (not used)

Sequre does **not** use Paillier or other DCR-based schemes. All HE is RLWE-based.

## Secret shares

For the MPC (non-HE) path, values are additively shared over the power-of-two ring $\mathbb{Z}_{2^L}$ (the default) or a
prime field $\mathbb{F}_p$ (`--use-field`):

$$x = x_1 + x_2 + \cdots + x_N \pmod{m}, \quad m = 2^L \text{ or } p$$

Shares and masks are drawn uniformly from the whole modulus with a cryptographically secure PRG, seeded pairwise between the parties over TLS. The shares seen by a coalition that misses at least one party (subject to the dealer caveat above) are therefore computationally indistinguishable from uniform: security rests on the PRG, not on perfect (information-theoretic) secrecy.

Values a single party must keep to itself come from its private stream, seeded from the operating system's randomness: the dealer's masks and random bits (truncation, comparisons, bit decomposition, the bitwise protocols) and each compute party's MPC ↔ MHE switching masks. The HE protocols' masks (collective bootstrapping, encryption to shares) come from Lattiseq's own generators, seeded the same way. Every such draw names its stream, so it stays private when a caller runs the protocol under the global stream (`global_stream()`, which every party, CP0 included, can compute). See [the PRG streams](../api/mpc/randomness.md).

## The MPC modulus and its statistical parameters

Sequre's MPC runs on one of two moduli of the same width $L$: the power-of-two ring $\mathbb{Z}_{2^L}$ (the default)
and the prime field $\mathbb{F}_p$, $p = 2^L - c$ (`--use-field`). Every party must run on the same one: the parties
compare their moduli and fixed-point settings when they connect, and stop if they differ. The parameters below depend
on the share width (`MPC_INT_SIZE`) and are the same on both moduli.

| `MPC_INT_SIZE` | $L$ | Field $p$ | $K$ | $F$ | $V$ | Truncation mask ($K + F + V$ bits), hiding | MPC → HE masks (3 parties), hiding | HE → MPC |
|---|---|---|---|---|---|---|---|---|
| 128 | 127 | $2^{127} - 1$ | 64 | 32 | 28 | 124 bits, $2^{-28}$ | 124 bits, $2^{-61}$ | $\lambda = 128$ |
| 192 (default) | 174 | $2^{174} - 3$ | 64 | 32 | 64 | 160 bits, $2^{-64}$ | 171 bits, $2^{-108}$ | $\lambda = 128$ |
| 256 | 251 | $2^{251} - 9$ | 128 | 64 | 56 | 248 bits, $2^{-56}$ | 248 bits, $2^{-121}$ | $\lambda = 128$ |

$K$ is a fixed-point value's total bits (values below $2^{K - F - 1}$ in magnitude), $F$ its fractional bits, $V$ the
truncation's statistical padding (`MPC_NBIT_K`, `MPC_NBIT_F`, `MPC_NBIT_V`). The MPC → HE masks have
$L - 2 - \lceil \log_2 n \rceil$ bits for $n$ compute parties (the table's column: two, besides the dealer): one bit
fewer, and hiding one bit less, with three or four compute parties, two with five to eight.

**Perfect hiding** (up to the PRG). Shares, Beaver partitions and Decor's openings are masked uniformly over the whole
modulus. The comparisons open values masked uniformly over the width they look at: the ring's sign test $-a + r \bmod
2^{\text{bits}}$, the field's $2a + r$ over $\mathbb{F}_p$, the equality test $a + r$ (mod $2^{n}$ on the ring, over
$\mathbb{F}_p$ on the field) and, on the ring, a uniformly shifted count and a masked bit; the ring normalizer opens $X -
r \bmod 2^K$ and masked bits. None of these depends on a statistical parameter.

**Statistical hiding.**

- **Truncation** (every fixed-point product). The dealer's mask $r$ has $K + F + V$ bits, and the parties open $a + r$
  (field) or $r - a$ (ring) for a product $a$ of $K + F$ bits: the opening is within a statistical distance of about
  $2^{-V}$ of $r$ alone. The truncated result is wrong (off by $2^{L - F}$ raw units on the ring, a random value on the
  field) when the masked sum wraps, with probability about $|a| / 2^{K + F + V}$: below $2^{-(V + 1)}$ for a product in
  the fixed-point range. With 128-bit shares that is $2^{-28}$ hiding and a failure probability up to about $2^{-29}$
  per truncated element, on either modulus: about one wrong element in $5 \cdot 10^8$ truncations of full-range
  products. With 192-bit shares (the default width) both are below $2^{-64}$.
- **The field's normalizer** (division and square root on field shares) opens its input under a mask of $K + V$ bits:
  hiding to $2^{-V}$.
- **The switches** between MPC and HE: see [Noise and masks in the MHE protocols](#noise-and-masks-in-the-mhe-protocols).
  They depend on the modulus' bit length, not on which modulus it is.

## Ring or field

Sequre shares secrets over the ring by default, and over the prime field when every party is started with
`--use-field`. On the ring, comparisons, division and square root are several times faster; products and Decor's
exp, sin and cos cost the same on both. The two also differ in where their protocols are exact.

**Where the protocols are exact.** Comparisons of fixed-point values are exact on the ring and statistical on the field;
equality tests are exact on both.

| Protocol | Ring $\mathbb{Z}_{2^L}$ | Field $\mathbb{F}_p$, $p = 2^L - c$ |
|---|---|---|
| `>`, `<` of two fixed-point values ($|d| < 2^K$) | exact: sign test over $K + 1$ bits | wrong with probability about $2|d| / 2^{K + F}$ ($< 2^{1 - F}$) |
| `>`, `<` of integers, wide differences, inside `delayed_truncation()` | exact for $|d| < 2^{L - 1}$ ($2^{K + F}$ inside `delayed_truncation()`) | exact for $|d| \le (p - 1) / 2$ |
| `==`, `!=` | exact for $|d| < 2^n$: $n = K$ (fixed point), $K + F + 1$ (inside `delayed_truncation()`), $L$ (integers, wide) | exact for $|d| < 2^n - c$: $n = K + F$ (fixed point), $L$ (otherwise) |
| Division, inverse, square root | normalizer exact for $0 < X < 2^{K - 1}$ raw units | normalizer exact for $0 < X < 2^K$ raw units (its opening hides to $2^{-V}$) |

Outside the fixed-point range the two moduli's comparisons differ. A difference of two fixed-point values is below $2^K$
raw units ($2^{K - F}$) in magnitude; a value built past that range (a sum of fixed-point values that reaches
$2^{K - F - 1}$, for example) is outside the range on both moduli, and `reveal` decodes it wrongly on both. The field's
`==`, `!=`, `>` and `<` look at $K + F$ bits of such a difference and the ring's at $K$ (`==`, `!=`) and $K + 1$ (`>`,
`<`): a fixed-point difference of $2^{K - F}$ compares equal to 0 on the ring and unequal on the field. Integer shares
use the modulus' $L$ bits on both.

## Decor and bitwise sharing

Sequre's nonlinear functions ([Nonlinear functions](../guides/nonlinear-functions.md)) and its ring comparisons,
division and square root add two kinds of messages to the MPC path. Neither needs a new assumption.

**Decor's opening.** Each call scales its input to $t$ and partitions it like a Beaver multiplication: the compute
parties open $t - r$ for a mask $r$ drawn uniformly over the whole modulus (field or ring) from the pairwise PRG
streams. The opening is uniform and independent of the input. Every call draws a fresh mask: two openings against the
same mask would reveal the difference of the two inputs.

**The dealer's role.** CP0 knows $r$: it deals the shares of $h(r)$ that the decomposition combines, and an XOR sharing
of $r$'s fractional bits for the carry. As with Beaver triples, CP0 together with any one compute party can recover $t$.
Decor adds no trust beyond the existing [dealer assumption](security-model.md#the-trusted-dealer).

**Bitwise sharing.** The carry, the ring sign test and the ring normalizer XOR-share bits among the compute parties,
packed into registers. Every mask is uniform over all bits of its register. What they open is masked uniformly over
the opened width: the XOR-masked operands of AND gates, Beaver partitions, the sign test's $-a + r \bmod 2^{\text{bits}}$,
the normalizer's $X - r \bmod 2^K$ and its masked one-hot bits, and each bit-to-arithmetic conversion's masked bit.

**Public checks.** Before any communication, every party checks the function, interval, degree and tolerance
(admissibility). The checks read public parameters only, so a refusal reveals nothing about the data.

**Inputs outside the interval** give wrong results (for example, $f(x - kp)$ for Decor's bounded functions), not a leak.
Only debug builds (`DEBUG = True`) open inputs, to warn about values outside the interval.

## Noise and masks in the MHE protocols

What each protocol reveals to the party that combines the shares (the hub):

- **Collective decryption.** Each compute party sends the hub $s_i \cdot c_1 + e_i$, with Gaussian noise $e_i$ of standard deviation `SEQURE_SIGMA_SMUDGE` (default $2^{10}$; values below 3.2 are rejected). Without noise, the hub could compute every key share as $s_i = \text{share} / c_1$; with it, recovering $s_i$ is a ring-LWE problem. The noise does not *flood* the ciphertext noise statistically, so a decrypted result still carries some information about the ciphertext's own noise (the IND-CPA-D setting). Flooding needs a standard deviation of about $2^{20}$ or more together with a larger scale, because the decryption error grows in proportion to it: the measured maximum error at the default scale $2^{34}$ is about $5 \cdot 10^{-5}$ at $2^{10}$, $5 \cdot 10^{-4}$ at $2^{14}$, and $3 \cdot 10^{-2}$ at $2^{20}$.
- **Decryption to the holder** (the default of `MPCMHE.decrypt` and `Ciphertensor.reveal`, behind `MPP.reveal_local`). Each compute party decrypts its own ciphertexts: it sends every other compute party the $c_1$ polynomial of each (never $c_0$) and gets back from each a decryption share $s_i \cdot c_1 + e_i$, smudged as above and sent to it alone; it adds its own $s \cdot c_1$ and $c_0$. The holder's view is the hub's view in a collective decryption (the same smudging guarantee). A party that is not the holder sees only $c_1$ polynomials, which are computed from ciphertexts and reveal nothing about the plaintexts under RLWE, and no share of anyone's decryption.
- **HE → MPC switching** (encryption to shares). Every compute party except the hub sends the hub its decryption share masked by a uniformly random polynomial, and keeps the negated mask. The hub decrypts the plaintext's coefficients under the others' masks, and each party decodes its coefficient share exactly into fixed-point shares (with the [exact encoder](../developers/ckks-operations.md#exact-encoding)).
    - **Masks:** $\lambda + \log_2 N + \lceil \log_2 \Delta \rceil + k - f$ bits, where $\lambda$ = `MHE_MPC_SWITCH_LAMBDA` (128), $k$ and $f$ are the fixed-point total and fractional bits, and $N$ is the ring degree. That is 208 bits for $N = 2^{14}$ at scale $2^{34}$.
    - **Hiding:** for slot values in the fixed-point range ($|v| < 2^{k-f-1}$), the hub's view is within statistical distance $2^{-128}$ of one that depends on neither the plaintext nor its noise.
    - **Level:** the masks need a ciphertext modulus about two bits wider than themselves: level 5 of `PN14QP438` with three parties. Ciphertexts below that level are bootstrapped first; those above are dropped to it, which also makes the switch cheaper.
- **MPC → HE switching** (shares to encryption). Only the hub sees the opened value $x - R$, where $R$ is the sum of the compute parties' masks, and the parties then encrypt their shares jointly. Each party exactly encodes its share and masks it with $s_i \cdot a$ for a common random polynomial $a$; the sum is a fresh encryption under the collective key.
    - **Masks:** as large as keeps $x - R$ from wrapping around the MPC modulus, $\lceil \log_2 p \rceil - 2 - \lceil \log_2 (\text{compute parties}) \rceil$ bits. That is 171 bits with 192-bit shares and three parties.
    - **Hiding:** a $k$-bit value is hidden up to a statistical distance of $2^{k - 1} / 2^{\text{mask bits}}$. That is $2^{-108}$ with 192-bit shares, $2^{-61}$ with 128-bit shares and $2^{-121}$ with 256-bit shares.
- **Collective bootstrapping (refresh).** Partial decryptions are masked with random integers of $\lambda + \log_2 \Delta$ bits in the coefficient domain ($\lambda = 128$), which hide the plaintext and its noise statistically for slot values up to about 1.

Values beyond the fixed-point range are hidden less well, in proportion to their magnitude.

## CKKS precision

CKKS is an **approximate** HE scheme — decrypted values have bounded error:

$$|\hat{m}_i - m_i| \leq \frac{\|e\|_\infty}{\Delta}$$

where $\Delta$ is the encoding scale. Shechi tracks scales and levels automatically, but users should be aware that:

- Each multiplication roughly doubles the error
- Rescaling removes one level but restores the scale
- Bootstrapping (refresh) restores levels at the cost of additional noise

## Choosing CKKS parameters

Shechi's key setup uses `PN14QP438`, the value of `DEFAULT_PARAMS` in `lattiseq/params.codon`. The other
predefined sets trade depth against speed:

| Workload | Recommended | Levels | Why |
|---|---|---|---|
| Light (few multiplications) | `PN12QP109` | 2 | Fastest, smallest keys |
| Medium | `PN14QP438` | 10 | Good balance (the default) |
| Heavy (deep circuits) | `PN15QP880` | 18 | More levels before bootstrap |
| Very heavy | `PN16QP1761` | 34 | Maximum depth |
