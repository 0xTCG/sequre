# Shechi runtime

The `MPCMHE` class in `stdlib/sequre/mpc/mhe.codon` is the runtime engine for **Multiparty Homomorphic Encryption** in Shechi. It orchestrates collective key generation, encryption, decryption, bootstrapping, and protocol switching between HE and MPC worlds.

## Architecture

```
MPCMHE[TP]
├── CryptoParams          (per-party CKKS state)
│   ├── sk_shard          (secret-key share)
│   ├── pk, rlk, rotks    (collective public keys)
│   ├── encoder / encryptor / decryptor / evaluator
│   └── params            (CKKS Parameters)
├── crp_gen               (Common Reference Polynomial sampler)
├── refresh_protocol      (collective bootstrapping)
├── comms: MPCComms[TP]   (network layer)
├── stats: MPCStats       (operation counters)
└── randomness: MPCRandomness
```

## CryptoParams

`CryptoParams` bundles all CKKS scheme objects for one party:

| Field | Type | Description |
|---|---|---|
| `sk_shard` | `SecretKey` | This party's secret-key share (party 0 holds a zero polynomial) |
| `pk` | `PublicKey` | Collectively generated public key |
| `rlk` | `RelinearizationKey` | Collectively generated relinearization key |
| `rotks` | `RotationKeySet` | Collectively generated rotation keys |
| `params` | `Parameters` | CKKS parameter set (ring degree, moduli, scale) |
| `encoder` | `EncoderComplex128` | CKKS complex encoder |
| `encryptor` | `PkEncryptor` | Public-key encryptor |
| `decryptor` | `Decryptor` | Partial decryptor (using `sk_shard`) |
| `evaluator` | `Evaluator` | HE evaluator (add, mul, rotate, rescale) |

## Collective Key Generation

`collective_init(params, prec)` runs the distributed setup:

1. **Secret key**: Each CP generates an independent `sk_shard`. CP0 holds a zero polynomial.
2. **Public key**: `_collective_pub_key_gen` — each party produces a CKG share from its `sk_shard` + common reference polynomial (CRP). Shares are aggregated to form a single `pk`.
3. **Relinearization key**: `_collective_relin_key_gen` — similar round with RKG shares.
4. **Rotation keys**: `_collective_rot_key_gen` — one RTG round per rotation index. Results are cached in debug mode (`_internal_mhe_rtks_*`).
5. **Refresh protocol**: Initialized for later collective bootstrapping.

```python
def collective_init(self, params, prec):
    kgen = new_key_generator(params)
    sk_shard = kgen.gen_secret_key()  # CP0 gets zero poly

    pk  = self._collective_pub_key_gen(params, sk_shard, self.crp_gen)
    rlk = self._collective_relin_key_gen(params, sk_shard, self.crp_gen)
    rtks = self._collective_rot_key_gen(params, sk_shard, self.crp_gen, ...)

    self.crypto_params.initialize(sk_shard, pk, rlk, rtks, prec)
```

## Encryption & Decryption

### `enc_vector[T](values, level=-1, scale=0.0) -> list[T]`

Encodes and encrypts a flat list of values into a list of CKKS ciphertexts (or plaintexts). Values are chunked by `slots` (number of CKKS slots per ciphertext), at the top level and the default scale, or at `level` and `scale` where given: `Ciphertensor` encodes a public operand of an addition at its receiving ciphertext's level and scale.

- `T = Ciphertext` → encrypt via public key
- `T = Plaintext` → encode only (no encryption)

### `decrypt(x, source_pid) -> list[Plaintext]`

Collective decryption. Behaviour depends on `source_pid`:

| `source_pid` | Meaning |
|---|---|
| `-2` (default) | Every compute party gets the plaintexts of its own ciphertexts, and no other party learns them. Each compute party sends the others the `c1` polynomial of each of its ciphertexts (never `c0`); each answers with its PCKS decryption share $s_i \cdot c_1 + e_i$ (smudged, `SEQURE_SIGMA_SMUDGE`), sent to that holder only; the holder adds its own $s \cdot c_1$ and $c_0$. Every compute party takes both rounds, whatever it holds (an empty list included) |
| `>= 1` | Decrypt the ciphertexts held by that compute party for every compute party (its list is broadcast once, so the others' lists do not matter) |
| `-1` | Ciphertexts already the same at every compute party (an aggregate), decrypted for every compute party |

CP0 holds a zero key share and takes no part; `source_pid = 0` is an error.

### `reveal[dtype](x, source_pid) -> list[dtype]`

Convenience: decrypt + decode in one call.

## HE Operations

All operations come in **in-place** (`i*`) and **copying** variants:

| Method | Operation |
|---|---|
| `iadd` / `add` | CT + CT element-wise add |
| `isub` / `sub` | CT − CT element-wise subtract |
| `imul` / `mul` | CT × CT/PT multiply (with automatic relinearization & refresh) |
| `iadd_const` / `add_const` | CT + scalar |
| `imul_const` / `mul_const` | CT × scalar |
| `irotate` / `rotate` | Galois rotation by `k` positions |
| `shift` | Slot-level shift with masking (handles cross-ciphertext boundaries) |
| `reduce_add` | Sum across slots within each ciphertext |
| `ineg` / `neg` | Negate |

### Rotation strategy

`irotate` uses direct rotation keys when `k <= LATTISEQ_ROTATION_KEYS_COUNT`. For larger `k`, it falls back to `irotate_butterfly` — a logarithmic decomposition using power-of-2 rotations:

```
k = 13 → binary 1101 → rotations by 1, 4, 8
```

## Refresh & Bootstrap

`refresh(x)` manages the CKKS noise budget:

1. **Rescale** — bring ciphertexts to default scale
2. **Bootstrap** — if any ciphertext's level is at or below `bootstrap_min_level`, run collective bootstrapping

The collective bootstrap uses the dCKKS `RefreshProtocol`:

- Each party generates a `RefreshShare` from its `sk_shard`
- Shares are aggregated at the hub party
- The hub produces a refreshed ciphertext at `max_level`

The `bootstrap_min_level` and `bootstrap_log_bound` parameters control the security/correctness trade-off.

## Switching between encryption and shares

These methods convert between the HE and MPC representations:

Both directions use statistically hiding masks and the exact encoder (`exact_encoder`), whose error does not grow with the masks. [Parameters and guarantees](../security/parameters.md#noise-and-masks-in-the-mhe-protocols) gives the mask sizes and guarantees.

### `additive_share_vector_to_ciphervector` (MPC → MHE)

1. Each compute party subtracts a random mask of `_mpc_to_mhe_mask_bits` bits (171 with 192-bit shares) from its share. The hub alone opens the result, `x - R`.
2. The parties now hold integer shares of `x`: `x - R + R_hub` at the hub, `R_i` at the others. Each party exactly encodes its share, as fixed point or, for integer shares, as integers.
3. Shares to encryption: for a common random polynomial `a` per ciphertext (from `crp_gen`), each party computes `encode(share_i) - sk_shard × a + e_i`.
4. The sum at the hub (or `target_pid`), paired with `a`, is a fresh ciphertext of `x`. The hub sends it to all parties unless there is a target.

### `ciphervector_to_additive_share_vector` (MHE → MPC)

1. Rescale, and find the lowest level whose modulus holds the masks (`_mhe_to_mpc_level`: level 5 for `PN14QP438`). A single holder (`source_pid`) drops its ciphertexts above that level to it before it broadcasts them.
2. Bootstrap the ciphertexts below that level, and drop the others to it.
3. Each party except the hub computes `sk_shard × c1 + M_i + e_i`, with `M_i` a uniformly random polynomial of `_mhe_to_mpc_mask_bits` bits (208 for N = 2^14), and keeps `-M_i`. The hub computes `sk_shard × c1`.
4. Aggregate at the hub, which yields `c0 + sum(sk_i × c1) + sum(M_i) + sum(e_i)`: the plaintext's coefficients under the others' masks, reconstructed exactly from their residues.
5. Every party decodes its coefficient share exactly into fixed-point slot values, its additive share modulo the MPC modulus.

### Conversions of the secure types

The secure types reach these two methods through conversions in `stdlib/sequre/types/internal.codon`:

| Method | Direction | Description |
|---|---|---|
| `Ciphertensor.to_sharetensor(mpc, ...)` | MHE → MPC | Decrypt via E2S into additive shares |
| `Sharetensor.to_ciphertensor(mpc)` | MPC → MHE | Re-encrypt via S2E into a collective ciphertext |
| `MPP.to_sharetensor(mpc)` | MHE → MPC | Convert partitioned encryption to shares |
| `Sharetensor.to_mpp(mpc, ratios)` | MPC → MHE | Convert shares to partitioned encryption |
| `MPA.to_sharetensor(mpc)` | MHE → MPC | Convert to shares: shares every compute party holds in the clear directly (each party shares its own); otherwise the aggregate, which every party first forms (a share held in the clear encrypted for it), so an MPA held in the clear at some parties and encrypted at others converts too |
| `Sharetensor.to_mpa(mpc)` | MPC → MHE | Convert shares to aggregated encryption |

The shares that `MPP.to_sharetensor` and `MPA.to_sharetensor` return are fixed point whatever the dtype: partitions switched from MHE come out fixed point, and integer partitions held in the clear are scaled to match, so that every party (the trusted dealer included) takes the same fixed-point steps. Integer values must therefore fit the fixed-point range, $|x| < 2^{k-f-1}$ (2^31 by default).

## Next steps

- **[Ciphertensor internals](ciphertensor-internals.md)** — How `Ciphertensor` wraps these MHE ops.
- **[Lattiseq](lattiseq.md)** — The CKKS engine underneath.
- **[MHE reference](../api/mpc/mhe.md)** — Full method reference.
