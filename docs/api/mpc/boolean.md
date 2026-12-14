# Comparisons and bits

Comparison protocols on additive shares, XOR-shared bit protocols used on the ring, and oblivious array access. `Sharetensor` operators (`>`, `<`, `==`, `!=`) call these automatically.

## `mpc.boolean`

_Defined in `stdlib/sequre/mpc/boolean.codon`_

Boolean circuits and comparison protocols over secret-shared values, implementing algorithms from Damgård et al., *"Unconditionally Secure Constant-Rounds MPC for Equality, Comparison, Bits and Exponentiation"*.

!!! note "Prime modulus vs. ring modulus"
    Protocols that interpolate polynomials over their modulus—`fan_in_or`, `prefix_or`, `fan_in_and`, `prefix_and`, `less_than_bits`, `less_than_bits_public`, and `demultiplexer`—require a prime modulus. Passing a power-of-two modulus (such as the ring or `16`) raises `ValueError` at every party before any communication. Ring shares use `mpc.bitwise`'s XOR-shared protocols instead.

| Method | Signature | Description |
|---|---|---|
| `bit_decomposition` | `(a, bitlen, small_modulus, modulus)` | Decompose shares into shared bits over `small_modulus` (prime on field; any modulus on ring) |
| `demultiplexer` | `(bits_matrix, modulus)` | One-hot decode from a matrix of secret-shared bits |
| `carries` | `(a_bits, b_bits, public, modulus)` | Compute carry bits for adding two secret-shared bit vectors |
| `bit_add` | `(a_bits, b_bits, public, modulus)` | Bitwise addition of secret-shared bit vectors |
| `fan_in_or` | `(a, modulus)` | OR reduction across the columns of a shared bit matrix |
| `prefix_or` | `(a, modulus)` | Prefix-OR across the columns of a shared bit matrix |
| `fan_in_and` | `(a, modulus)` | AND reduction (via De Morgan + `fan_in_or`) |
| `prefix_and` | `(a, modulus)` | Prefix-AND (via De Morgan + `prefix_or`) |
| `flip_bit` | `(a, modulus)` | Negate shared bits: $1 - a$ |
| `is_positive` | `(a, modulus, nbits=MPC_MODULUS_BITS)` | $[a > 0]$ as a shared bit (see details below) |
| `is_nonzero` | `(a, modulus, nbits=MPC_MODULUS_BITS)` | $[a \ne 0]$ as a shared bit, exact (see details below) |
| `less_than_bits_public` | `(a, b_pub, modulus)` | Bitwise $a < b$ where `b` is public |
| `less_than_bits` | `(a, b, modulus)` | Bitwise $a < b$ on secret-shared bit vectors |
| `less_than_public` | `(a, bpub, modulus)` | $a < b$ with public `b` (scalars, 1-D, 2-D) |
| `less_than` | `(a, b, modulus)` | $a < b$ on secret-shared values (scalars, 1-D, 2-D) |
| `not_less_than` | `(a, b, modulus)` | $a \geq b$ on secret-shared values |
| `not_less_than_public` | `(a, bpub, modulus)` | $a \geq b$ with public `b` |
| `greater_than_public` | `(a, bpub, modulus)` | $a > b$ with public `b` |
| `greater_than` | `(a, b, modulus)` | $a > b$ on secret-shared values |
| `not_greater_than` | `(a, b, modulus)` | $a \leq b$ on secret-shared values |
| `not_greater_than_public` | `(a, bpub, modulus)` | $a \leq b$ with public `b` |

### `is_positive(a, modulus, nbits=MPC_MODULUS_BITS)`

Computes $[a > 0]$ as a shared bit:

- **Ring:** Delegates to `mpc.bitwise.sign_ring` over the modulus bits (`nbits` is ignored). Exact for all $\lvert a \rvert < 2^{L-1}$.
- **Field:** Opens $2a$ under a uniform field mask and detects overflow by comparing the low `nbits` bits of the mask and opening. Exact for all $\lvert a \rvert \le (p-1)/2$ when using the default (`nbits = L`); with smaller `nbits` (e.g., `K + F` for `Sharetensor` fixed-point differences), it errs with probability $\approx 2\lvert a \rvert / 2^{\text{nbits}}$.

### `is_nonzero(a, modulus, nbits=MPC_MODULUS_BITS)`

Computes $[a \ne 0]$ as an **exact** shared bit:

- **Field (4 rounds):** Opens $a + r$ for a uniform field element $r$, then runs an OR over the XOR of the low `nbits` bits (two fan-in ORs and a table lookup). Exact for $\lvert a \rvert < 2^{\text{nbits}} - c$, where $p = 2^L - c$ ($c \in \{1, 3, 9\}$ for 128-, 192-, and 256-bit shares), which covers every value at the default `nbits`.
- **Ring (3 rounds):** Opens $a + r \bmod 2^{\text{nbits}}$, counts differing bits against $r$ under a uniform shift, and selects a one-hot bit from the dealer. Exact for $\lvert a \rvert < 2^{\text{nbits}}$; empty inputs return empty results.
- **`Sharetensor` usage:** `==` and `!=` use `is_nonzero` on both moduli: over $K + F$ bits (field) or $K$ bits (ring) for fixed-point differences, $K + F + 1$ bits (ring) inside `delayed_truncation()`, and all $L$ bits for integers or wide differences.

### Comparison helpers (`less_than_public` through `not_greater_than_public`)

All ten comparison methods pass `is_positive`'s default bit width (`MPC_MODULUS_BITS`). They are exact on both moduli (including negative public operands) whenever $\lvert a - b \rvert$ fits the signed range ($\le (p-1)/2$ on the field; $< 2^{L-1}$ on the ring).

## `mpc.bitwise`

_Defined in `stdlib/sequre/mpc/bitwise.codon`_

Bitwise (XOR) secret sharing. Compute parties hold registers whose XOR is the secret, packed so one machine word covers `PACKING_SIZE` secret bits. CP0 supplies masks via pairwise PRG streams, just as for arithmetic Beaver partitions. Ring comparisons, division, square root, and Decor's carry protocol are built on top of these primitives.

| Method | Signature | Description |
|---|---|---|
| `share_from` | `(data, source_pid)` | XOR-share `data` from `source_pid` across compute parties |
| `share_from_trusted_dealer` | `(data)` | XOR-share the dealer's `data` |
| `reveal` | `(value)` | Open XOR shares to compute parties |
| `land` | `(a, b)` | Bitwise AND (2 rounds; operands partitioned separately) |
| `lor` | `(a, b)` | Bitwise OR (2 rounds; carry/prefix circuits partition both in 1 round) |
| `lor_public` | `(a, b)` | Bitwise OR with a public operand (local) |
| `prefix_or` | `(x, bitlen, dtype=mpc_uint)` | Prefix-OR over bits `bitlen - 1 .. j` in $\lceil \log_2(\text{bitlen}) \rceil$ rounds |
| `carry_out_public` | `(a_pub, b, num_bits)` | Carry-out of adding public `a_pub` and XOR-shared `b` ($\log_2$ depth) |
| `carry_out_public_arithmetic` | `(a_pub, b, num_bits, modulus)` | Same carry-out, converted to arithmetic shares |
| `sign_ring` | `(a, modulus, bits)` | $[a > 0]$ for ring shares with value in $(-2^{\text{bits}-1}, 2^{\text{bits}-1})$ |
| `normalizer` | `(x, modulus)` | Return $(4^i, 2^i)$ scaling positive ring $x$ so $x \cdot 4^i \in [2^{K-2}, 2^K)$ |

*(Other associative prefix operations go through `_prefix_op(x, op, bitlen, dtype)`, just as `prefix_or` and the carry circuits do.)*

## `mpc.collections`

_Defined in `stdlib/sequre/mpc/collections.codon`_

Higher-level secure collection primitives.

| Function | Signature | Description |
|---|---|---|
| `oblivious_get` | `(mpc, secret_keys, key_bit_len, public_array, delimiter_prime, modulus)` | Read `public_array` at secret indices `secret_keys` using bit-decomposition and demultiplexing |
