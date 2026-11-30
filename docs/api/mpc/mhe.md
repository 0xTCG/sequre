# MHE

`mpc.mhe` is Shechi's runtime: collective keys, encryption and decryption, ciphertext arithmetic, refresh, and the
switch between ciphertexts and shares. [Shechi runtime](../../developers/shechi-runtime.md) explains how it works.

_Defined in `stdlib/sequre/mpc/mhe.codon`_

Multiparty homomorphic encryption based on the CKKS scheme. Provides collective key generation, ciphertext operations, E2S/S2E protocol switching, and collective bootstrapping.

## Fields

| Field | Type | Description |
|---|---|---|
| `crp_gen` | `UniformSampler` | Common reference polynomial generator |
| `crypto_params` | `CryptoParams` | Aggregated CKKS scheme state (keys, encoder, encryptor, decryptor, evaluator) |
| `refresh_protocol` | `RefreshProtocol` | Collective bootstrapping protocol |
| `bootstrap_min_level` | `int` | Minimum ciphertext level required for safe bootstrapping |
| `bootstrap_log_bound` | `int` | Log2 of the smudging noise bound for bootstrapping |
| `bootstrap_safe` | `bool` | Whether current parameters are safe for collective bootstrapping |

## Setup & key generation

| Method | Signature | Description |
|---|---|---|
| `default_setup` | `()` | Initialize CKKS with default parameters and generate all collective keys |
| `collective_init` | `(params, prec)` | Full collective initialization with custom CKKS parameters and precision |

## Encoding & encryption

| Method | Signature | Description |
|---|---|---|
| `enc_vector[T]` | `(values, level=-1, scale=0.0)` | Encode and encrypt a list of values into a list of `Ciphertext` or `Plaintext` (type selected by `T`), at the top level and the default scale, or at `level` and `scale` where given |
| `enc_public_vector` | `(values)` | Trivial encryptions of public values (the same at every party), laid out as `enc_vector` lays them out: identical at every party, noiseless, no public-key encryption |
| `decrypt` | `(x, source_pid=-2)` | Collectively decrypt ciphertexts. `-2` (default): every compute party gets the plaintexts of its own ciphertexts and no other party learns them; each sends the others only the `c1` of its ciphertexts and gets back their decryption shares, so every compute party must call it, with an empty list if it holds none. A compute party's PID: that party's ciphertexts, decrypted for every compute party. `-1`: ciphertexts that are the same at every compute party (an aggregate, whose every operation keeps its copies the same, or ones collected from their holder), decrypted for every compute party, each decrypting its own copy (debug builds first check that the copies are the same, and raise at every compute party if not). CP0 takes no part (`source_pid=0` is an error). See [Security model](../../security/security-model.md#what-each-reveal-discloses) |
| `decode[dtype]` | `(enc)` | Decode a list of `Plaintext` into `list[dtype]` (`int`, `float`, or `complex`) |
| `reveal[dtype]` | `(x, source_pid=-2)` | Decrypt then decode (convenience wrapper; same `source_pid` modes) |

## E2S / S2E protocol switching

| Method | Signature | Description |
|---|---|---|
| `cipher_to_additive_plaintext` | `(ct, hub_pid)` | E2S: convert a `Ciphertext` to an `AdditiveShareBigint` |
| `additive_plaintext_to_cipher` | `(secret_share, hub_pid)` | S2E: convert an `AdditiveShareBigint` back to a `Ciphertext` |
| `additive_share_vector_to_ciphervector` | `(shared_tensor, modulus, is_fp, target_pid=-1)` | MPC→MHE: convert MPC secret shares to a ciphervector |
| `ciphervector_to_additive_share_vector` | `(ciphervector, number_of_elements, modulus, source_pid)` | MHE→MPC: convert a ciphervector to MPC secret shares. A compute party's PID: that party's ciphertexts (the others' are ignored). `-1`: ciphertexts that are the same at every compute party (an aggregate, or ones collected from their holder): each party switches its own copy (debug builds check the copies first, as `decrypt` does). The ciphertexts are rescaled and, below the switch's level, bootstrapped in place (an aggregate's copies in the broadcast mode, alike). Placeholders (nil-ideal ciphertexts, the padding of unequal partitions) switch as zeros |

## Ciphertext arithmetic (in-place)

| Method | Signature | Description |
|---|---|---|
| `ineg` | `(x)` | Negate ciphertexts in-place |
| `iadd` | `(x, y)` | Add ciphertexts in-place: $x \mathrel{+}= y$ |
| `isub` | `(x, y)` | Subtract ciphertexts in-place: $x \mathrel{-}= y$ |
| `imul[T]` | `(x, y, x_is_broadcast, y_is_broadcast, no_refresh)` | Multiply ciphertexts in-place (auto-relinearizes for `Ciphertext × Ciphertext`) |
| `imul_noboot[T]` | `(x, y)` | Multiply ciphertexts in-place without bootstrapping |
| `iadd_const` | `(x, constant)` | Add a scalar constant in-place |
| `isub_const` | `(x, constant)` | Subtract a scalar constant in-place |
| `imul_const` | `(x, constant)` | Multiply by a scalar constant in-place |
| `irotate` | `(x, k)` | Rotate ciphertext slots left by `k` positions in-place, for any `k` (modulo the slots, either sign) |
| `irotate_butterfly` | `(x, k)` | Butterfly-decomposed rotation for large `k` |

## Ciphertext arithmetic (out-of-place)

| Method | Signature | Description |
|---|---|---|
| `neg` | `(x)` | Return negated copy |
| `add` | `(x, y)` | Return sum of ciphervectors |
| `sub` | `(x, y)` | Return difference of ciphervectors |
| `mul` | `(x, y, x_is_broadcast=False, y_is_broadcast=False)` | Return product of ciphervectors; as in `imul`, an operand flagged broadcast (the same ciphertexts at every party) is refreshed in the broadcast mode, one bootstrap for every party |
| `mul_noboot` | `(x, y)` | Return product without bootstrapping |
| `add_const` | `(x, constant)` | Return ciphervector + constant |
| `sub_const` | `(x, constant)` | Return ciphervector − constant |
| `mul_const` | `(x, constant)` | Return ciphervector × constant |
| `rotate` | `(x, k)` | Return rotated copy |

## Level & scale management

| Method | Signature | Description |
|---|---|---|
| `rescale` | `(x, target_scale)` | Rescale ciphertexts to `target_scale` |
| `requires_bootstrap` | `(x, min_level_distance=0)` | Check which ciphertexts need bootstrapping (returns `list[bool]`) |
| `bootstrap` | `(x, is_broadcast=False, min_level_distance=0, copies_identical=False)` | Collectively bootstrap ciphertexts that need it. With `is_broadcast` (ciphertexts that are the same at every party, such as an aggregate) one bootstrap serves every party: each takes the hub's copy and gets its refresh, so the copies come out the same, also where they had come apart (debug builds check them first, as `decrypt` does); `copies_identical=True` (the switch to MPC, on ciphertexts it just received from one party or an aggregate's copies) bootstraps each party's own copy without the hub's sent first. Otherwise one council decides, and each party's ciphertexts are bootstrapped in rounds of their own |
| `refresh` | `(x, is_broadcast=False, min_level_distance=0)` | Rescale then bootstrap as needed (recommended before heavy computation) |
| `refresh_council` | `(x, status=0)` | One refresh council among the compute parties that also carries a status from each: rescale `x`, then one collect gives every party's status and which of its ciphertexts need a collective bootstrap. Returns every compute party's status (the same list at each), so that the caller can raise at every party alike when one is nonzero; every bootstrap any party needs runs first, whatever the statuses. `x` may be empty: the parties need only hold the same number of councils |
| `drop_level` | `(a, out_level)` | Drop ciphertext level (works on `list[Ciphertext]` and `list[list[Ciphertext]]`). A ciphertext below `bootstrap_min_level` cannot be bootstrapped: its next refresh raises a `ValueError` at every compute party. A product added to a ciphertext dropped to that level is rescaled first (with its own levels), so that the sum stays at the level without a rescale pending and refreshes |
| `flatten_levels` | `(x)` | Drop all ciphertexts in a matrix to the minimum level. Returns `(matrix, min_level)` |

## Shifting & reduction

| Method | Signature | Description |
|---|---|---|
| `shift` | `(x, step, is_broadcast=False)` | Shift ciphervector by `step` slots (inter-ciphertext, with masking); with `is_broadcast` the masked products of a broadcast `x` refresh in the broadcast mode |
| `shift_noboot` | `(x, step)` | Shift without bootstrapping |
| `reduce_add` | `(x, size, keep_dims=True, is_broadcast=False)` | Sum-reduce a ciphervector along the slot axis; with `is_broadcast` the mask product of a broadcast `x` refreshes in the broadcast mode |

## Masking

| Method | Signature | Description |
|---|---|---|
| `mask_one[T]` | `(x, idx, complement=False)` | Keep a single slot (or every other one) of a ciphertext or ciphervector (a public plaintext mask) |
| `mask_range[T]` | `(x, start, stop, complement=False)` | Keep slots `[start, stop)`, `0 <= start <= stop <= slots`, of a ciphertext (or every other one; a public plaintext mask) |

## Utilities

| Method | Signature | Description |
|---|---|---|
| `zero_cipher` | `()` | The trivial encryption of zero, `(0, 0)`: identical at every party and free |
| `trivial_cipher` | `(plaintext)` | The trivial encryption `(plaintext, 0)` of a public plaintext |
