# Comparisons and bits

Comparison protocols on additive shares, the XOR-shared bit protocols behind them on the ring, and oblivious
array access. `Sharetensor`'s `>`, `<`, `==` and `!=` call these.

## `mpc.boolean`

_Defined in `stdlib/sequre/mpc/boolean.codon`_

Boolean circuits and comparison protocols over secret-shared values. Implements algorithms from _"Unconditionally Secure Constant-Rounds MPC for Equality, Comparison, Bits and Exponentiation"_ by Damgård et al.

The bit protocols that interpolate a polynomial over their modulus (`fan_in_or` and the protocols built on it:
`prefix_or`, `fan_in_and`, `prefix_and`, `less_than_bits`, `less_than_bits_public`, `demultiplexer`) need a prime
modulus: given a power of two (the ring, or a small one such as 16) they raise `ValueError` at every party before any
communication. Ring shares use `mpc.bitwise`'s XOR-shared protocols instead.

| Method | Signature | Description |
|---|---|---|
| `bit_decomposition` | `(a, bitlen, small_modulus, modulus)` | Decompose secret-shared values into secret-shared bits, over `small_modulus` (prime on the field; on the ring any, a power of two included) |
| `demultiplexer` | `(bits_matrix, modulus)` | One-hot decode from a matrix of secret-shared bits |
| `carries` | `(a_bits, b_bits, public, modulus)` | Compute carry bits when adding two secret-shared bit representations |
| `bit_add` | `(a_bits, b_bits, public, modulus)` | Bitwise addition of secret-shared bit decompositions |
| `fan_in_or` | `(a, modulus)` | Compute OR reduction over the columns of a shared bit matrix |
| `prefix_or` | `(a, modulus)` | Compute prefix-OR over the columns of a shared bit matrix |
| `fan_in_and` | `(a, modulus)` | Compute AND reduction (via De Morgan + `fan_in_or`) |
| `prefix_and` | `(a, modulus)` | Compute prefix-AND (via De Morgan + `prefix_or`) |
| `flip_bit` | `(a, modulus)` | Negate shared bits: $1 - a$ |
| `is_positive` | `(a, modulus, nbits=MPC_MODULUS_BITS)` | $[a > 0]$ as a shared bit. On the ring: the sign test over the modulus' bits (`mpc.bitwise.sign_ring`), exact for every $\lvert a \rvert < 2^{L-1}$ (`nbits` is ignored). On the field: the parity of $2a$, masked by a uniform field element and opened, whose overflow is found by comparing the low `nbits` bits of the mask and the opening: exact for every $\lvert a \rvert \le (p-1)/2$ with the default (all $L$ bits), wrong with probability about $2\lvert a \rvert / 2^{\text{nbits}}$ with fewer (Sharetensor comparisons pass $K + F$ for differences of two fixed-point values) |
| `is_nonzero` | `(a, modulus, nbits=MPC_MODULUS_BITS)` | $[a \ne 0]$ as a shared bit, exact (not just with high probability). On the field: $a + r$ is opened for a uniform field element $r$, and an OR over the XOR of the low `nbits` bits of $r$ and the opening decides (two fan-in ORs, a table lookup: 4 rounds); exact for every $\lvert a \rvert < 2^{\text{nbits}} - c$, where $p = 2^L - c$ ($c$ = 1, 3 and 9 with 128-, 192- and 256-bit shares): with the default, every value. On the ring: $a + r \bmod 2^{\text{nbits}}$ is opened, then the count of its bits that differ from $r$'s under a uniform shift, and a one-hot bit of the dealer's becomes the result (3 rounds); exact for every $\lvert a \rvert < 2^{\text{nbits}}$, and an empty input gives an empty result. Sharetensor `==` and `!=` use it on both moduli (over $K + F$ bits on the field and $K$ on the ring for differences of two fixed-point values, all $L$ bits for integers and wide differences, $K + F + 1$ on the ring inside `delayed_truncation()`) |
| `less_than_bits_public` | `(a, b_pub, modulus)` | Bitwise comparison $a < b$ where `b` is public |
| `less_than_bits` | `(a, b, modulus)` | Bitwise comparison $a < b$ where both are secret-shared |
| `less_than_public` | `(a, bpub, modulus)` | Comparison $a < b$ where `b` is public. Works on scalars, 1D, and 2D inputs |
| `less_than` | `(a, b, modulus)` | Comparison $a < b$ on secret-shared values. Works on scalars, 1D, and 2D inputs |
| `not_less_than` | `(a, b, modulus)` | Comparison $a \geq b$ on secret-shared values |
| `not_less_than_public` | `(a, bpub, modulus)` | Comparison $a \geq b$ where `b` is public |
| `greater_than_public` | `(a, bpub, modulus)` | Comparison $a > b$ where `b` is public |
| `greater_than` | `(a, b, modulus)` | Comparison $a > b$ on secret-shared values |
| `not_greater_than` | `(a, b, modulus)` | Comparison $a \leq b$ on secret-shared values |
| `not_greater_than_public` | `(a, bpub, modulus)` | Comparison $a \leq b$ where `b` is public |

The comparison methods from `less_than_public` on take `is_positive`'s default width: exact on both moduli whenever the
difference of their operands lies in the signed range ($\lvert a - b \rvert \le (p-1)/2$ on the field, $< 2^{L-1}$ on the ring;
on the field all $L$ bits), negative public operands included.

## `mpc.bitwise`

_Defined in `stdlib/sequre/mpc/bitwise.codon`_

Bitwise (XOR) secret sharing. The compute parties hold registers whose XOR is the secret, packed so that one machine
instruction covers `PACKING_SIZE` secret bits. The dealer (CP0) supplies the masks through the pairwise PRG streams, as
for the arithmetic Beaver partitions. On top of the bit operations sit a carry computation of logarithmic depth, a sign
test for ring shares and a normalizer for ring shares. Comparisons, division and square root on the ring, and Decor's
carry, use them.

| Method | Signature | Description |
|---|---|---|
| `share_from` | `(data, source_pid)` | XOR-share data held by `source_pid` among the compute parties |
| `share_from_trusted_dealer` | `(data)` | XOR-share the dealer's data |
| `reveal` | `(value)` | Open XOR shares to the compute parties |
| `land`, `lor`, `lor_public` | `(a, b)` | AND (two rounds: each operand is partitioned in its own opening; the carry and prefix circuits partition both in one), OR (the same), OR with a public operand (local) |
| `prefix_or` | `(x, bitlen, dtype=mpc_uint)` | Bit $j$ of the result is the OR of bits $bitlen - 1, \dots, j$ of the XOR-shared registers $x$, in $\lceil \log_2 bitlen \rceil$ rounds (the ring normalizer finds the leading one with it). Other associative operations go through `_prefix_op(x, op, bitlen, dtype)`, as the carries do |
| `carry_out_public` | `(a_pub, b, num_bits)` | The carry out of adding a public value and an XOR-shared one ($\log_2$ depth) |
| `carry_out_public_arithmetic` | `(a_pub, b, num_bits, modulus)` | The same carry, returned as arithmetic shares |
| `sign_ring` | `(a, modulus, bits)` | $[a > 0]$ for ring shares whose value lies in $(-2^{bits - 1}, 2^{bits - 1})$ |
| `normalizer` | `(x, modulus)` | $(4^i, 2^i)$ with $x \cdot 4^i \in [2^{K-2}, 2^K)$: scales a positive ring value into $[1/4, 1)$ for division and square root |

## `mpc.collections`

_Defined in `stdlib/sequre/mpc/collections.codon`_

Higher-level secure collection primitives.

| Function | Signature | Description |
|---|---|---|
| `oblivious_get` | `(mpc, secret_keys, key_bit_len, public_array, delimiter_prime, modulus)` | Oblivious array access: retrieve elements from `public_array` at secret indices `secret_keys` using bit-decomposition and demultiplexing |
