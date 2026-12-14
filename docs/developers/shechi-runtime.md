# Shechi runtime

`MPCMHE` in `stdlib/sequre/mpc/mhe.codon` is Shechi's runtime engine for **Multiparty Homomorphic Encryption (MHE)**. It orchestrates collective key generation, encryption, decryption, collective bootstrapping, and HE ↔ MPC switching.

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

## `CryptoParams`

`CryptoParams` holds one party's CKKS objects:

| Field | Type | Description |
|---|---|---|
| `sk_shard` | `SecretKey` | Party's secret-key share (CP0 holds a zero polynomial) |
| `pk` | `PublicKey` | Collectively generated public key |
| `rlk` | `RelinearizationKey` | Collectively generated relinearization key |
| `rotks` | `RotationKeySet` | Collectively generated rotation keys |
| `params` | `Parameters` | CKKS parameter set (ring degree, moduli, scale) |
| `encoder` | `EncoderComplex128` | CKKS complex encoder |
| `encryptor` | `PkEncryptor` | Public-key encryptor |
| `decryptor` | `Decryptor` | Partial decryptor using `sk_shard` |
| `evaluator` | `Evaluator` | HE evaluator (add, mul, rotate, rescale) |

## Collective key generation

`collective_init(params, prec)` runs the distributed setup:

1. **Secret key:** Each compute party generates an independent `sk_shard`; CP0 sets a zero polynomial.
2. **Public key (`_collective_pub_key_gen`):** Each party computes a CKG share from `sk_shard` and the common reference polynomial (CRP); shares sum to `pk`.
3. **Relinearization key (`_collective_relin_key_gen`):** Combines RKG shares across two rounds.
4. **Rotation keys (`_collective_rot_key_gen`):** Runs one RTG round per rotation index (cached in debug mode under `_internal_mhe_rtks_*`).
5. **Refresh protocol:** Initializes collective bootstrapping.

```python
def collective_init(self, params, prec):
    kgen = new_key_generator(params)
    sk_shard = kgen.gen_secret_key()  # CP0 gets zero poly

    pk  = self._collective_pub_key_gen(params, sk_shard, self.crp_gen)
    rlk = self._collective_relin_key_gen(params, sk_shard, self.crp_gen)
    rtks = self._collective_rot_key_gen(params, sk_shard, self.crp_gen, ...)

    self.crypto_params.initialize(sk_shard, pk, rlk, rtks, prec)
```

## Encryption and decryption

### `enc_vector[T](values, level=-1, scale=0.0) -> list[T]`

Chunks a flat list by `slots` and encodes/encrypts it into `list[Ciphertext]` (`T = Ciphertext`) or encodes only into `list[Plaintext]` (`T = Plaintext`). By default it uses the top level and default scale; passing `level` and `scale` targets a specific ciphertext's level and scale (used by `Ciphertensor` when adding public operands without extra rescales).

### `decrypt(x, source_pid=-2) -> list[Plaintext]`

Runs collective decryption across the compute parties (CP0 holds a zero key share and never participates; `source_pid = 0` raises an error):

| `source_pid` | Behaviour |
|---|---|
| `-2` *(default)* | **Per-party private decryption:** Each compute party sends only the `c1` polynomials of its ciphertexts (never `c0`) and receives smudged PCKS shares $s_i \cdot c_1 + e_i$ (`SEQURE_SIGMA_SMUDGE`) back. Every compute party must take both rounds, passing `[]` if it holds nothing. |
| `>= 1` | **Targeted broadcast:** Broadcasts compute party `source_pid`'s ciphertexts and decrypts them for all compute parties (others' `x` are ignored). |
| `-1` | **Broadcast / aggregate:** Decrypts ciphertexts already identical at every compute party for all compute parties. |

### `reveal[dtype](x, source_pid=-2) -> list[dtype]`

Convenience wrapper combining `decrypt` and `decode`.

## HE operations

Every operation provides **in-place** (`i*`) and **copying** variants:

| Method | Operation |
|---|---|
| `iadd` / `add` | Ciphertext + ciphertext element-wise addition |
| `isub` / `sub` | Ciphertext − ciphertext element-wise subtraction |
| `imul` / `mul` | Ciphertext × ciphertext/plaintext multiplication (auto-relinearizes and refreshes) |
| `iadd_const` / `add_const` | Ciphertext + scalar |
| `imul_const` / `mul_const` | Ciphertext × scalar |
| `irotate` / `rotate` | Galois slot rotation by `k` positions |
| `shift` | Cross-ciphertext slot shift with masking |
| `reduce_add` | Sum slots within each ciphertext |
| `ineg` / `neg` | Negate |

### Rotation strategy

`irotate` uses direct rotation keys when `k <= LATTISEQ_ROTATION_KEYS_COUNT`. For larger shifts, `irotate_butterfly` decomposes `k` into powers of two:

```
k = 13  →  binary 1101  →  rotations by 1, 4, 8
```

## Refresh and bootstrap

`refresh(x)` restores a ciphertext's multiplicative depth:

1. **Rescale** ciphertexts to the default scale.
2. **Bootstrap** collectively via dCKKS `RefreshProtocol` if any ciphertext's level is $\le$ `bootstrap_min_level`:
    - Each party computes a masked `RefreshShare` using its `sk_shard`.
    - The hub aggregates shares to produce a refreshed ciphertext at `max_level`.

`bootstrap_min_level` and `bootstrap_log_bound` govern the security/correctness trade-off.

## Switching between encryption and shares

Both conversion directions use statistically hiding masks and the `ExactEncoder`, whose error does not grow with mask size. See [Noise and masks in the MHE protocols](../security/parameters.md#noise-and-masks-in-the-mhe-protocols) for bounds.

### `additive_share_vector_to_ciphervector` (MPC → MHE)

1. Each compute party subtracts a random mask of `_mpc_to_mhe_mask_bits` bits (`171` for 192-bit shares) from its share and opens `x - R` to the hub alone.
2. The parties now hold integer shares of `x` (`x - R + R_hub` at the hub; `R_i` at the others) and encode them exactly as fixed point (or integers for integer shares).
3. Using a common random polynomial `a` from `crp_gen`, each party computes `encode(share_i) - sk_shard * a + e_i`.
4. Summing at the hub (or `target_pid`) paired with `a` yields a fresh ciphertext of `x`, which the hub broadcasts unless a single `target_pid` was requested.

### `ciphervector_to_additive_share_vector` (MHE → MPC)

1. Rescale ciphertexts, and identify the lowest level whose modulus fits the masks (`_mhe_to_mpc_level`: level 5 on `PN14QP438`). A single holder (`source_pid`) drops higher-level ciphertexts to that level before broadcasting.
2. Collectively bootstrap any ciphertexts below `_mhe_to_mpc_level` and drop others down to it.
3. Non-hub compute parties compute `sk_shard * c1 + M_i + e_i` using a uniform `_mhe_to_mpc_mask_bits`-bit polynomial `M_i` (`208` bits for $N = 2^{14}$), keeping `-M_i` as their share; the hub computes `sk_shard * c1`.
4. Summing at the hub yields `c0 + sum(sk_i * c1) + sum(M_i) + sum(e_i)` (the plaintext coefficients under the others' masks, reconstructed exactly from RNS residues).
5. Every compute party decodes its coefficient share into fixed-point slot values modulo the MPC modulus.

### Conversions of the secure types

The high-level types call these routines from `stdlib/sequre/types/internal.codon`:

| Method | Direction | Description |
|---|---|---|
| `Ciphertensor.to_sharetensor(mpc, ...)` | MHE → MPC | Decrypt via E2S into additive shares |
| `Sharetensor.to_ciphertensor(mpc)` | MPC → MHE | Re-encrypt via S2E into a collective `Ciphertensor` |
| `MPP.to_sharetensor(mpc)` | MHE → MPC | Convert partitioned data to `Sharetensor` |
| `Sharetensor.to_mpp(mpc, ratios)` | MPC → MHE | Convert shares to partitioned encryption |
| `MPA.to_sharetensor(mpc)` | MHE → MPC | Share plaintext shares directly if all parties hold them in the clear; otherwise form and switch the aggregate |
| `Sharetensor.to_mpa(mpc)` | MPC → MHE | Convert shares to an `MPA` |

`MPP.to_sharetensor` and `MPA.to_sharetensor` always return fixed-point shares (even when plaintext partitions hold integers) so all parties, including CP0, take identical fixed-point steps. Integer inputs must therefore fit the fixed-point range ($\lvert x \rvert < 2^{K - F - 1}$, i.e., $2^{31}$ by default).

## Next steps

- **[Ciphertensor internals](ciphertensor-internals.md)** — How `Ciphertensor` wraps these MHE ops.
- **[Lattiseq](lattiseq.md)** — The CKKS engine underneath.
- **[MHE reference](../api/mpc/mhe.md)** — Complete method reference.
