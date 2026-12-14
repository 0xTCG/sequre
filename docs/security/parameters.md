# Parameters and guarantees

This page details the cryptographic numbers behind the [security model](security-model.md): hardness assumptions, modulus and mask sizes, statistical hiding bounds, and CKKS precision.

## Hardness assumption

### Ring Learning with Errors (RLWE)

CKKS and all homomorphic encryption in Shechi rely on the **RLWE problem** over the cyclotomic ring $R = \mathbb{Z}[X]/(X^N+1)$:

!!! abstract "RLWE assumption"
    Given polynomials $(a_i, b_i = a_i \cdot s + e_i) \in R_q^2$ where $s \leftarrow \chi_s$ and $e_i \leftarrow \chi_e$, it is computationally infeasible to distinguish $(a_i, b_i)$ from uniform random pairs in $R_q^2$.

Key parameters:

- **$N$ (ring degree):** Controls security level and slot count ($N \in \{4096, 8192, 16384, 32768, 65536\}$).
- **$q$ (ciphertext modulus):** Product of RNS primes; larger $q$ supports deeper circuits at the cost of lower security for fixed $N$.
- **$\sigma$ (Gaussian width):** Error standard deviation (typically `3.2`).

Security is estimated with the [Lattice Estimator](https://github.com/malb/lattice-estimator). Sequre's default parameters target **128-bit security**.

### Decisional composite residuosity (not used)

Sequre does **not** use Paillier or other DCR-based schemes. All HE is RLWE-based.

## Secret shares

On the MPC path, values are additively shared over the power-of-two ring $\mathbb{Z}_{2^L}$ (default) or the prime field $\mathbb{F}_p$ (`--use-field`):

$$x = x_1 + x_2 + \cdots + x_N \pmod{m}, \quad m = 2^L \text{ or } p$$

### Where randomness comes from

- **Pairwise PRG streams:** Seeded over TLS between each pair of parties. Shares and masks drawn from these streams are computationally indistinguishable from uniform to any coalition missing at least one party (subject to the [dealer assumption](security-model.md#the-trusted-dealer)), so secrecy rests on the PRG rather than information-theoretic randomness.
- **Private PRG streams:** Seeded from OS randomness and never shared. CP0 draws truncation, comparison, bit-decomposition, and bitwise masks from its private stream; compute parties draw MPC ↔ MHE switching masks from theirs.
- **Lattiseq generators:** Collective bootstrapping and E2S masks use Lattiseq's own OS-seeded generators.

Because protocols explicitly name their private or pairwise streams, calling them inside `global_stream()` keeps all protocol secrets private. See [Randomness](../api/mpc/randomness.md).

## The MPC modulus and its statistical parameters

Every party must run with the same modulus and share width; parties verify this at startup and abort on mismatch. Parameters are determined by `MPC_INT_SIZE`:

| `MPC_INT_SIZE` | $L$ | Field $p$ | $K$ | $F$ | $V$ | Truncation mask ($K+F+V$) | MPC → HE mask (3 parties) | HE → MPC |
|---|---|---|---|---|---|---|---|---|
| `128` | `127` | $2^{127} - 1$ | `64` | `32` | `28` | 124 bits (hiding $2^{-28}$) | 124 bits (hiding $2^{-61}$) | $\lambda = 128$ |
| `192` *(default)* | `174` | $2^{174} - 3$ | `64` | `32` | `64` | 160 bits (hiding $2^{-64}$) | 171 bits (hiding $2^{-108}$) | $\lambda = 128$ |
| `256` | `251` | $2^{251} - 9$ | `128` | `64` | `56` | 248 bits (hiding $2^{-56}$) | 248 bits (hiding $2^{-121}$) | $\lambda = 128$ |

- **$K$ (`MPC_NBIT_K`):** Total fixed-point bit width (magnitudes must stay below $2^{K - F - 1}$).
- **$F$ (`MPC_NBIT_F`):** Fractional bit width.
- **$V$ (`MPC_NBIT_V`):** Statistical padding bits for truncation and field normalization masks.
- **MPC → HE mask width:** $L - 2 - \lceil \log_2 n \rceil$ bits for $n$ compute parties (the table shows 3 total parties, i.e., $n = 2$; $n \in \{3, 4\}$ loses 1 bit of mask and hiding, and $n \in \{5..8\}$ loses 2 bits).

### Perfect vs. statistical hiding

- **Perfect hiding (up to the PRG):** Shares, Beaver partitions, Decor openings, comparisons (ring sign test $-a + r \bmod 2^{\text{bits}}$, field $2a + r \bmod p$, equality $a + r$, ring shifted bit count and masked bit), and the ring normalizer ($X - r \bmod 2^K$ and masked bits) are masked uniformly over their opened width with no statistical error parameter.
- **Truncation (statistical):** CP0 deals a $(K + F + V)$-bit mask $r$, and parties open $a + r$ (field) or $r - a$ (ring) for a $(K + F)$-bit product $a$. The opening is within statistical distance $\approx 2^{-V}$ of $r$ alone. If the masked sum wraps around the modulus (probability $\approx \lvert a \rvert / 2^{K + F + V}$, $< 2^{-(V+1)}$ in range), the truncated element is wrong (off by $2^{L-F}$ raw units on the ring, random on the field). With 128-bit shares that is $\le 2^{-28}$ hiding and $\approx 2^{-29}$ failure rate ($\sim 1$ per $5 \times 10^8$ full-range truncations); with 192-bit shares both are $< 2^{-64}$.
- **Field normalizer (statistical):** Division and square root on field shares open their input under a $(K + V)$-bit mask, hiding to $2^{-V}$.
- **MPC ↔ HE switches:** See [Noise and masks in the MHE protocols](#noise-and-masks-in-the-mhe-protocols) (depends on bit width $L$, not ring vs. field).

## Ring or field

Sequre defaults to the ring $\mathbb{Z}_{2^L}$; `--use-field` selects the prime field $\mathbb{F}_p$. On the ring, comparisons, division, and square root are many times faster, while products and Decor's `exp`, `sin`, and `cos` cost the same on both.

### Where protocols are exact

Fixed-point comparisons (`>`, `<`) are **exact on the ring** and **statistical on the field**; equality tests (`==`, `!=`) are exact on both:

| Protocol | Ring ($\mathbb{Z}_{2^L}$) | Field ($\mathbb{F}_p$, $p = 2^L - c$) |
|---|---|---|
| `>`, `<` on fixed-point differences ($\lvert d \rvert < 2^K$) | Exact ($K + 1$-bit sign test) | Error prob. $\approx 2\lvert d \rvert / 2^{K + F}$ ($< 2^{1 - F}$) |
| `>`, `<` on integers, wide diffs, or `delayed_truncation()` | Exact for $\lvert d \rvert < 2^{L - 1}$ ($2^{K + F}$ in `delayed_truncation()`) | Exact for $\lvert d \rvert \le (p - 1) / 2$ |
| `==`, `!=` | Exact for $\lvert d \rvert < 2^n$ ($n = K$ FP, $K + F + 1$ delayed, $L$ int/wide) | Exact for $\lvert d \rvert < 2^n - c$ ($n = K + F$ FP, $L$ int/wide) |
| Division, inverse, square root | Normalizer exact for $0 < X < 2^{K - 1}$ raw units | Normalizer exact for $0 < X < 2^K$ raw units (hiding $2^{-V}$) |

**Out-of-range behaviour:** Fixed-point values must stay within $\lvert x \rvert < 2^{K-F-1}$ (and differences within $2^K$ raw units, i.e., $2^{K-F}$). Values exceeding that range decode wrongly in `reveal` on both moduli. Furthermore, fixed-point comparisons inspect $K + F$ bits on the field vs. $K$ (`==`, `!=`) or $K + 1$ (`>`, `<`) bits on the ring, so a fixed-point difference of $2^{K-F}$ compares equal to `0` on the ring and unequal on the field. Integer shares use all $L$ bits on both.

## Decor and bitwise sharing

Nonlinear functions ([Nonlinear functions](../guides/nonlinear-functions.md)) and ring comparisons/division/square-root add two message patterns without introducing new trust assumptions:

- **Decor's opening:** Each call scales its input to $t$ and opens $t - r$ for a fresh uniform mask $r$ drawn over the full modulus from pairwise streams. Opening against a fresh mask reveals nothing; masks are never reused.
- **Dealer's role:** CP0 knows $r$ and deals shares of $h(r)$ plus an XOR sharing of $r$'s fractional bits for carries. As with Beaver triples, CP0 + one compute party can recover $t$, adding nothing beyond the existing [dealer assumption](security-model.md#the-trusted-dealer).
- **Bitwise sharing:** Carries, the ring sign test, and the ring normalizer pack XOR-shared bits into registers with uniform full-width masks. All opened values (AND-gate operands, Beaver partitions, sign test $-a + r \bmod 2^{\text{bits}}$, normalizer $X - r \bmod 2^K$ and one-hot bits, and bit-to-arithmetic masks) are uniformly masked over their opened width.
- **Public parameter checks:** Admissibility checks inspect only public parameters (`func`, `interval`, `degree`, `tolerance`) before any communication, leaking no data on rejection.
- **Out-of-interval inputs:** With `clip=False`, out-of-interval inputs produce wrong values (e.g., $f(x - kp)$ in Decor) rather than leaking data. Only `DEBUG = True` builds open inputs to warn on out-of-range values.

## Noise and masks in the MHE protocols

Here is what the combining party (the hub, or the ciphertext holder) learns in each MHE protocol:

- **Collective decryption:** Compute parties send $s_i \cdot c_1 + e_i$ to the hub with Gaussian smudging noise $e_i$ of standard deviation `SEQURE_SIGMA_SMUDGE` (default $2^{10}$; values $< 3.2$ are rejected). Without noise, the hub could solve $s_i = \text{share}/c_1$; with it, recovering $s_i$ is RLWE-hard.
    - *IND-CPA-D note:* The default $2^{10}$ smudging does not statistically flood the ciphertext's own noise. Statistical flooding requires $\sigma \ge 2^{20}$ alongside a larger scale, as error scales with $\sigma$: at default scale $2^{34}$, measured max error is $\approx 5 \times 10^{-5}$ ($\sigma = 2^{10}$), $5 \times 10^{-4}$ ($\sigma = 2^{14}$), and $3 \times 10^{-2}$ ($\sigma = 2^{20}$).
- **Decryption to the holder (`MPCMHE.decrypt`, `Ciphertensor.reveal`, `MPP.reveal_local`):** Each compute party sends only $c_1$ (never $c_0$) to the other compute parties and receives back their smudged decryption shares $s_i \cdot c_1 + e_i$. The holder has the same smudging view as the hub in collective decryption; non-holders see only $c_1$, which reveals nothing under RLWE.
- **HE → MPC switching (`E2S`):** Non-hub compute parties mask their decryption shares with a uniform polynomial $M_i$ and keep $-M_i$; the hub decrypts the masked coefficients and each party decodes its share via the [ExactEncoder](../developers/ckks-operations.md#exact-encoding).
    - *Mask width:* $\lambda + \log_2 N + \lceil \log_2 \Delta \rceil + k - f$ bits ($\lambda = 128$ via `MHE_MPC_SWITCH_LAMBDA`), or **208 bits** for $N = 2^{14}, \Delta = 2^{34}$.
    - *Hiding:* Within statistical distance $2^{-128}$ for slot values in the fixed-point range ($\lvert v \rvert < 2^{k - f - 1}$).
    - *Level:* Requires a ciphertext modulus ~2 bits wider than the masks (level 5 on `PN14QP438` with 3 parties). Lower ciphertexts are bootstrapped first; higher ones are dropped to that level.
- **MPC → HE switching (`S2E`):** Only the hub observes $x - R$ (where $R$ is the sum of parties' masks); parties then jointly encrypt their integer shares under $s_i \cdot a$.
    - *Mask width:* $\lceil \log_2 p \rceil - 2 - \lceil \log_2 (\text{compute parties}) \rceil$ bits (171 bits with 192-bit shares and 3 parties), preventing wrap-around.
    - *Hiding:* Statistical distance $2^{k-1} / 2^{\text{mask bits}}$ for $k$-bit values ($2^{-108}$ for 192-bit shares, $2^{-61}$ for 128-bit, $2^{-121}$ for 256-bit).
- **Collective bootstrapping (refresh):** Partial decryptions are masked in the coefficient domain with $\lambda + \log_2 \Delta$ bits ($\lambda = 128$), statistically hiding plaintexts and noise for slot values up to $\sim 1$.

*(Values outside the fixed-point range are hidden proportionally less well as their magnitude grows.)*

## CKKS precision

CKKS is an **approximate** HE scheme whose decryption error satisfies:

$$|\hat{m}_i - m_i| \leq \frac{\|e\|_\infty}{\Delta}$$

where $\Delta$ is the encoding scale. Shechi manages scales and levels automatically, though keep in mind:

- Each multiplication roughly doubles the error.
- Rescaling consumes one level and restores the scale.
- Collective bootstrapping restores levels while adding a small amount of noise.

## Choosing CKKS parameters

Shechi uses `PN14QP438` (`DEFAULT_PARAMS` in `lattiseq/params.codon`). Other parameter sets trade depth for speed:

| Workload | Recommended | Levels | Trade-off |
|---|---|---|---|
| Light (few multiplications) | `PN12QP109` | 2 | Fastest, smallest keys |
| Medium | `PN14QP438` *(default)* | 10 | Balanced depth and speed |
| Heavy (deep circuits) | `PN15QP880` | 18 | More levels before bootstrap |
| Very heavy | `PN16QP1761` | 34 | Maximum multiplicative depth |
