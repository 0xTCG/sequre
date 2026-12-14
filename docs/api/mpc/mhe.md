# MHE

_Defined in `stdlib/sequre/mpc/mhe.codon`_

`mpc.mhe` (`MPCMHE`) is Shechi's multiparty homomorphic encryption engine built on CKKS. It manages collective keys, encryption and decryption, ciphertext arithmetic, collective bootstrapping, and E2S/S2E switching. See [Shechi runtime](../../developers/shechi-runtime.md) for how these protocols work internally.

## Fields

| Field | Type | Description |
|---|---|---|
| `crp_gen` | `UniformSampler` | Common reference polynomial generator |
| `crypto_params` | `CryptoParams` | CKKS state (keys, encoder, encryptor, decryptor, evaluator) |
| `refresh_protocol` | `RefreshProtocol` | Collective bootstrapping protocol |
| `bootstrap_min_level` | `int` | Minimum level required for safe bootstrapping |
| `bootstrap_log_bound` | `int` | $\log_2$ of the smudging noise bound for bootstrapping |
| `bootstrap_safe` | `bool` | Whether current parameters permit safe collective bootstrapping |

## Setup and key generation

| Method | Signature | Description |
|---|---|---|
| `default_setup` | `()` | Initialize CKKS with default parameters and generate all collective keys |
| `collective_init` | `(params, prec)` | Collective initialization with custom CKKS parameters and precision |

## Encoding and encryption

| Method | Signature | Description |
|---|---|---|
| `enc_vector[T]` | `(values, level=-1, scale=0.0)` | Encode and encrypt `values` into `list[Ciphertext]` or `list[Plaintext]` |
| `enc_public_vector` | `(values)` | Encode public values (identical at every party) as noiseless trivial encryptions `(Encode(v), 0)` |
| `decrypt` | `(x, source_pid=-2)` | Collectively decrypt ciphertexts (see modes below) |
| `decode[dtype]` | `(enc)` | Decode `list[Plaintext]` into `list[dtype]` (`int`, `float`, or `complex`) |
| `reveal[dtype]` | `(x, source_pid=-2)` | Decrypt and decode in one call (same `source_pid` modes as `decrypt`) |

### `enc_vector[T](values, level=-1, scale=0.0)`

Encodes and encrypts a flat list into CKKS ciphertexts (`T = Ciphertext`) or plaintexts (`T = Plaintext`). By default, values are encoded at the top level and default scale; pass `level` and `scale` to target a specific ciphertext level and scale (e.g., matching a receiving ciphertext in `Ciphertensor` addition).

### `decrypt(x, source_pid=-2)`

Collectively decrypts ciphertexts across the compute parties. CP0 holds a zero key share and never participates (`source_pid = 0` raises an error). See [What each reveal discloses](../../security/security-model.md#what-each-reveal-discloses).

| `source_pid` | Behaviour |
|---|---|
| `-2` *(default)* | **Per-party private decryption:** Each compute party decrypts only its own ciphertexts and learns nothing about the others'. Each sends only its `c1` polynomials and receives smudged decryption shares back. Must be called by every compute party (pass `[]` if empty). |
| `>= 1` | **Targeted broadcast decryption:** Broadcasts compute party `source_pid`'s ciphertexts and decrypts them for all compute parties (other parties' `x` are ignored). |
| `-1` | **Broadcast / aggregate decryption:** Decrypts ciphertexts already identical at every compute party (such as an `MPA` aggregate). In debug builds, verifies the copies match before decrypting. |

## E2S / S2E protocol switching

| Method | Signature | Description |
|---|---|---|
| `cipher_to_additive_plaintext` | `(ct, hub_pid)` | E2S: convert a `Ciphertext` to an `AdditiveShareBigint` |
| `additive_plaintext_to_cipher` | `(secret_share, hub_pid)` | S2E: convert an `AdditiveShareBigint` to a `Ciphertext` |
| `additive_share_vector_to_ciphervector` | `(shared_tensor, modulus, is_fp, target_pid=-1)` | MPC → MHE: convert MPC shares to a ciphervector |
| `ciphervector_to_additive_share_vector` | `(ciphervector, number_of_elements, modulus, source_pid)` | MHE → MPC: convert a ciphervector to MPC shares |

**`source_pid` for `ciphervector_to_additive_share_vector`:**

- `>= 1`: Converts compute party `source_pid`'s ciphervector (other parties' inputs are ignored).
- `-1`: Converts a ciphervector that is identical at every compute party (debug builds verify equality first). Each party switches its own copy.
- **Level adjustment:** Ciphertexts are rescaled and, if below the switch level, bootstrapped in place (in broadcast mode for `-1`). Nil-ideal placeholders (from padding unequal partitions) switch to zeros.

## Ciphertext arithmetic (in-place)

| Method | Signature | Description |
|---|---|---|
| `ineg` | `(x)` | Negate ciphertexts in place |
| `iadd` | `(x, y)` | Add ciphertexts in place: $x \mathrel{+}= y$ |
| `isub` | `(x, y)` | Subtract ciphertexts in place: $x \mathrel{-}= y$ |
| `imul[T]` | `(x, y, x_is_broadcast, y_is_broadcast, no_refresh)` | Multiply in place (auto-relinearizes `Ciphertext × Ciphertext`) |
| `imul_noboot[T]` | `(x, y)` | Multiply in place without bootstrapping |
| `iadd_const` | `(x, constant)` | Add a scalar constant in place |
| `isub_const` | `(x, constant)` | Subtract a scalar constant in place |
| `imul_const` | `(x, constant)` | Multiply by a scalar constant in place |
| `irotate` | `(x, k)` | Rotate slots left by any integer `k` (modulo slots, either sign) in place |
| `irotate_butterfly` | `(x, k)` | Butterfly-decomposed rotation for large `k` |

## Ciphertext arithmetic (out-of-place)

| Method | Signature | Description |
|---|---|---|
| `neg` | `(x)` | Return negated copy |
| `add` | `(x, y)` | Return sum of ciphervectors |
| `sub` | `(x, y)` | Return difference of ciphervectors |
| `mul` | `(x, y, x_is_broadcast=False, y_is_broadcast=False)` | Return product (operands with `*_is_broadcast=True` use broadcast bootstrap) |
| `mul_noboot` | `(x, y)` | Return product without bootstrapping |
| `add_const` | `(x, constant)` | Return `x + constant` |
| `sub_const` | `(x, constant)` | Return `x - constant` |
| `mul_const` | `(x, constant)` | Return `x * constant` |
| `rotate` | `(x, k)` | Return rotated copy |

## Level and scale management

| Method | Signature | Description |
|---|---|---|
| `rescale` | `(x, target_scale)` | Rescale ciphertexts to `target_scale` |
| `requires_bootstrap` | `(x, min_level_distance=0)` | Return `list[bool]` indicating which ciphertexts need bootstrapping |
| `bootstrap` | `(x, is_broadcast=False, min_level_distance=0, copies_identical=False)` | Collectively bootstrap ciphertexts that need it |
| `refresh` | `(x, is_broadcast=False, min_level_distance=0)` | Rescale, then bootstrap as needed |
| `refresh_council` | `(x, status=0)` | Run a collective refresh and status check across compute parties |
| `drop_level` | `(a, out_level)` | Drop ciphertext level (`list[Ciphertext]` or `list[list[Ciphertext]]`) |
| `flatten_levels` | `(x)` | Drop all ciphertexts in a matrix to the minimum level; returns `(matrix, min_level)` |

**Notes on bootstrapping and levels:**

- **`bootstrap` modes:** By default, one council decides and each party's ciphertexts are bootstrapped in dedicated rounds. With `is_broadcast=True` (identical ciphertexts across parties, such as an aggregate), every party takes the hub's refreshed copy so one bootstrap serves all (debug builds verify equality first). With `copies_identical=True` (used by MHE → MPC switching on already-synchronized ciphertexts), each party bootstraps its own copy without sending the hub's copy first.
- **`refresh_council(x, status=0)`:** Rescales `x`, then runs a single collect to gather every compute party's `status` and bootstrap flags. Every needed bootstrap runs before returning the list of statuses, so callers can raise uniformly if any party reported a nonzero status. `x` may be empty as long as all parties hold the same number of councils.
- **`drop_level`:** Dropping a ciphertext below `bootstrap_min_level` prevents future bootstrapping (the next refresh raises `ValueError` at every compute party). Adding a product to a ciphertext at `bootstrap_min_level` rescales the product first so the sum remains refreshable.

## Shifting and reduction

| Method | Signature | Description |
|---|---|---|
| `shift` | `(x, step, is_broadcast=False)` | Shift ciphervector by `step` slots (uses broadcast refresh when `is_broadcast=True`) |
| `shift_noboot` | `(x, step)` | Shift without bootstrapping |
| `reduce_add` | `(x, size, keep_dims=True, is_broadcast=False)` | Sum-reduce along the slot axis (uses broadcast refresh when `is_broadcast=True`) |

## Masking

| Method | Signature | Description |
|---|---|---|
| `mask_one[T]` | `(x, idx, complement=False)` | Keep (or zero out with `complement=True`) slot `idx` with a public plaintext mask |
| `mask_range[T]` | `(x, start, stop, complement=False)` | Keep (or zero out) slots `[start, stop)` (`0 <= start <= stop <= slots`) |

## Utilities

| Method | Signature | Description |
|---|---|---|
| `zero_cipher` | `()` | Return the free, broadcast trivial encryption of zero `(0, 0)` |
| `trivial_cipher` | `(plaintext)` | Return the trivial encryption `(plaintext, 0)` of a public `Plaintext` |
